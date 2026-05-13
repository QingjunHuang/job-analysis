import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
import logging
from typing import List, Dict, Tuple, Optional
import urllib.parse
import json
import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.by import By
from selenium.common.exceptions import TimeoutException, WebDriverException
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.chrome.service import Service

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - 爬虫日志: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

BASE_DOMAIN = "https://www.yingjiesheng.com"
SEARCH_DOMAIN = "https://q.yingjiesheng.com/jobs/search/"
DEFAULT_TIMEOUT = 25
DEFAULT_RETRY_TIMES = 4


class RecruitmentSpider:
    """应届生求职网 - 招聘信息采集器（多线程版，支持断点续传 + WAF绕过 + 动态渲染）"""

    def __init__(self):
        # Selenium 相关（延迟初始化，全局唯一）
        self.driver = None
        self.waf_cookie_value = None          # 缓存WAF Cookie的值
        self.global_use_selenium = False       # 全局标志：一旦启用Selenium，后续所有请求都用它
        self._lock = threading.Lock()          # 用于保护共享资源的锁

        # 数据写入相关（多线程共享）
        self.data_queue = queue.Queue()
        self.writer_thread = None
        self.output_file = None
        self.header_written = False
        self.writer_running = True
        self.batch_size = 500                  # 每500条写入一次，平衡实时性和IO压力

    def _init_selenium_driver(self):
        """初始化Selenium Chrome无头浏览器（使用webdriver-manager自动管理驱动）"""
        with self._lock:
            if self.driver is None:
                chrome_options = Options()
                chrome_options.add_argument('--headless')
                chrome_options.add_argument('--no-sandbox')
                chrome_options.add_argument('--disable-dev-shm-usage')
                chrome_options.add_argument('--disable-gpu')
                chrome_options.add_argument('--window-size=1920,1080')
                chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36')
                service = Service(ChromeDriverManager().install())
                self.driver = webdriver.Chrome(service=service, options=chrome_options)
                self.driver.set_page_load_timeout(30)

    def _obtain_rendered_page(self, url: str) -> Tuple[Optional[str], Optional[str]]:
        """
        使用Selenium访问URL，等待页面渲染完成，返回 (渲染后的HTML, acw_sc__v2 Cookie值)
        """
        self._init_selenium_driver()  # 确保driver已初始化

        try:
            logging.info(f"🚀 启动Selenium加载页面: {url}")
            self.driver.get(url)

            # 等待职位列表出现
            WebDriverWait(self.driver, 15).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, ".search-list-item-wrapper, .sensors_exposure"))
            )

            rendered_html = self.driver.page_source

            # 获取'acw_sc__v2' Cookie
            cookies = self.driver.get_cookies()
            waf_cookie = None
            for cookie in cookies:
                if cookie['name'] == 'acw_sc__v2':
                    waf_cookie = cookie['value']
                    logging.info(f"✅ 成功获取WAF Cookie: {waf_cookie[:10]}...")
                    break

            return rendered_html, waf_cookie
        except TimeoutException:
            logging.error("Selenium等待页面加载超时，可能职位列表未出现或WAF验证失败")
            return None, None
        except WebDriverException as e:
            logging.error(f"Selenium发生异常: {e}")
            return None, None

    def _close_driver(self):
        """显式关闭Selenium驱动"""
        with self._lock:
            if self.driver:
                self.driver.quit()
                self.driver = None

    def _start_writer(self, output_file: str):
        """启动数据写入线程"""
        self.output_file = output_file
        self.writer_running = True
        self.writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
        self.writer_thread.start()

    def _writer_loop(self):
        """写入线程：从队列中获取数据，批量写入CSV"""
        buffer = []
        while self.writer_running or not self.data_queue.empty():
            try:
                # 等待最多1秒，以便能检测到停止信号
                data = self.data_queue.get(timeout=1)
                if data is None:  # 结束信号
                    break
                buffer.append(data)
                if len(buffer) >= self.batch_size:  # 批量写入
                    self._flush_buffer_to_file(buffer)
                    buffer = []
            except queue.Empty:
                continue
        # 最后将剩余数据写入
        if buffer:
            self._flush_buffer_to_file(buffer)
        logging.info("写入线程已停止")

    def _flush_buffer_to_file(self, buffer: List[Dict]):
        """将缓冲区数据写入CSV文件（线程安全）"""
        if not buffer:
            return
        df = pd.DataFrame(buffer)
        df.to_csv(
            self.output_file,
            mode='a',
            index=False,
            encoding='utf-8-sig',
            header=not self.header_written
        )
        self.header_written = True
        logging.info(f"💾 已写入 {len(buffer)} 条数据至 {self.output_file}")

    def _load_state(self, state_file: str):
        """加载状态文件，返回 completed_tasks 集合 和 task_progress 字典"""
        if os.path.exists(state_file):
            try:
                with open(state_file, 'r', encoding='utf-8') as f:
                    state = json.load(f)
                completed = set(state.get('completed', []))
                progress = state.get('progress', {})
                logging.info(f"📌 加载状态文件，已完成 {len(completed)} 个任务，{len(progress)} 个任务进行中")
                return completed, progress
            except Exception as e:
                logging.warning(f"读取状态文件失败: {e}，将重新开始")
        return set(), {}

    def _save_state(self, state_file: str, completed: set, progress: dict):
        """保存状态到文件（线程安全，通过锁保护）"""
        with self._lock:  # 使用同一个锁保护状态文件写入
            try:
                state = {
                    'completed': list(completed),
                    'progress': progress
                }
                with open(state_file, 'w', encoding='utf-8') as f:
                    json.dump(state, f, ensure_ascii=False, indent=2)
                logging.debug(f"状态已保存至 {state_file}")
            except Exception as e:
                logging.error(f"保存状态文件失败: {e}")

    def _fetch_with_requests(self, target_city: str, search_key: str, page_num: int, session: requests.Session) -> Tuple[Optional[List[Dict]], bool]:
        """
        使用给定的session获取页面，不处理WAF。
        返回 (数据列表, 是否需要Selenium的标志)
        """
        search_content = f"{target_city} {search_key}"
        encoded_content = urllib.parse.quote(search_content)
        base_request_url = f"{SEARCH_DOMAIN}{encoded_content}"
        request_params = {'page': page_num}

        # 如果已有缓存的WAF Cookie，则带上
        if self.waf_cookie_value:
            session.cookies.set('acw_sc__v2', self.waf_cookie_value)

        for retry_idx in range(1, DEFAULT_RETRY_TIMES + 1):
            try:
                logging.info(f"requests获取 {target_city} - {search_key} 第{page_num}页 (尝试 {retry_idx}/{DEFAULT_RETRY_TIMES})")
                response = session.get(base_request_url, params=request_params, timeout=DEFAULT_TIMEOUT)
                response.encoding = 'utf-8'
                html_text = response.text

                # 检测WAF
                if 'acw_sc__v2' in html_text or 'aliyunwaf' in html_text:
                    logging.warning("检测到WAF防护，需要Selenium")
                    return None, True  # 告诉调用者需要Selenium

                if response.status_code != 200:
                    logging.error(f"HTTP错误: {response.status_code}")
                    if retry_idx < DEFAULT_RETRY_TIMES:
                        time.sleep(6 * retry_idx)
                        continue
                    else:
                        return [], False

                job_list = self.extract_job_info(html_text, target_city, search_key)
                if job_list:
                    return job_list, False
                else:
                    logging.warning("解析到0条数据")
                    if retry_idx < DEFAULT_RETRY_TIMES:
                        time.sleep(6 * retry_idx)
                        continue
                    else:
                        return [], False
            except Exception as e:
                logging.error(f"requests异常: {e}")
                if retry_idx < DEFAULT_RETRY_TIMES:
                    time.sleep(6 * retry_idx)
                else:
                    return [], False
        return [], False

    def _fetch_with_selenium(self, target_city: str, search_key: str, page_num: int) -> List[Dict]:
        """使用Selenium获取页面并解析"""
        search_content = f"{target_city} {search_key}"
        encoded_content = urllib.parse.quote(search_content)
        base_request_url = f"{SEARCH_DOMAIN}{encoded_content}"
        request_params = {'page': page_num}
        full_url = base_request_url + "?" + urllib.parse.urlencode(request_params)

        rendered_html, waf_cookie = self._obtain_rendered_page(full_url)
        if rendered_html:
            if waf_cookie:
                self.waf_cookie_value = waf_cookie
                # 注意：这里不设置session，因为后续新session创建时会从全局变量取cookie
            job_list = self.extract_job_info(rendered_html, target_city, search_key)
            return job_list if job_list else []
        else:
            return []

    def extract_job_info(self, html_content: str, target_city: str, search_key: str) -> List[Dict]:
        """解析职位列表页数据（已无URL字段）"""
        soup = BeautifulSoup(html_content, 'html.parser')
        job_data_list = []

        job_containers = soup.find_all('div', class_='search-list-item-wrapper')
        if not job_containers:
            job_containers = soup.find_all('div', class_='sensors_exposure')
            if not job_containers:
                page_title = soup.title.string if soup.title else "无标题"
                logging.warning(f"未找到职位容器，页面标题: {page_title}")
                return []

        logging.info(f"检测到 {len(job_containers)} 个职位容器")

        for container in job_containers:
            try:
                title_container = container.find('div', class_='left-title-name')
                job_title = ''
                if title_container:
                    text_cut_elem = title_container.find('div', class_='text-cut')
                    if text_cut_elem:
                        job_title = text_cut_elem.get_text(strip=True)

                company_container = container.find('div', class_='left-detail-company')
                company_name = company_container.get_text(strip=True) if company_container else ''

                salary_container = container.find('div', class_='right-salary')
                salary_range = salary_container.get_text(strip=True) if salary_container else '面议'

                work_location, exp_requirement, edu_requirement = '', '', ''
                tag_box = container.find('div', class_='left-tag')
                if tag_box:
                    tag_items = tag_box.find_all('span', class_='left-tag-item')
                    if len(tag_items) >= 1:
                        work_location = tag_items[0].get_text(strip=True)
                    if len(tag_items) >= 2:
                        exp_requirement = tag_items[1].get_text(strip=True)
                    if len(tag_items) >= 3:
                        edu_requirement = tag_items[2].get_text(strip=True)

                company_property, company_scale, industry_field = '', '', ''
                detail_box = container.find('div', class_='left-detail')
                if detail_box:
                    nature_items = detail_box.find_all('div', class_='left-detail-nature')
                    if len(nature_items) >= 1:
                        company_property = nature_items[0].get_text(strip=True)
                    if len(nature_items) >= 2:
                        company_scale = nature_items[1].get_text(strip=True)
                    if len(nature_items) >= 3:
                        industry_field = nature_items[2].get_text(strip=True)

                desc_segments = [work_location, exp_requirement, edu_requirement, industry_field]
                job_desc_preview = ' '.join(filter(None, desc_segments))

                all_tags = list(filter(None, [exp_requirement, edu_requirement, company_property, company_scale]))
                tags_combined = '|'.join(all_tags)

                job_info_dict = {
                    '职位名称': job_title,
                    '公司名称': company_name,
                    '薪资范围': salary_range,
                    '工作地点': work_location,
                    '经验要求': exp_requirement,
                    '学历要求': edu_requirement,
                    '公司性质': company_property,
                    '公司规模': company_scale,
                    '所属行业': industry_field,
                    '职位描述预览': job_desc_preview,
                    '职位标签': tags_combined,
                    '搜索城市': target_city,
                    '搜索关键词': search_key
                }

                if job_title:
                    job_data_list.append(job_info_dict)
                else:
                    logging.debug("过滤掉无职位名称的无效记录")
            except Exception as e:
                logging.debug(f"解析单个职位容器失败: {str(e)}")
                continue

        logging.info(f"成功解析出 {len(job_data_list)} 条有效职位记录")
        return job_data_list

    def _process_single_task(self, city: str, keyword: str, max_pages: int, state_file: str):
        """
        处理单个城市-关键词任务（由线程池调用）
        返回 (city, keyword, 成功页数, 总记录数)
        """
        task_key = f"{city}_{keyword}"

        # 从状态文件中获取起始页
        completed_tasks, task_progress = self._load_state(state_file)
        if task_key in completed_tasks:
            logging.info(f"任务 {task_key} 已完成，跳过")
            return city, keyword, 0, 0

        start_page = 1
        if task_key in task_progress:
            start_page = task_progress[task_key] + 1
            if start_page > max_pages:
                return city, keyword, 0, 0

        # 为当前任务创建专属session，并配置连接池
        session = requests.Session()
        session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
            'Connection': 'keep-alive',
            'Referer': BASE_DOMAIN
        })
        # 增加连接池大小，避免多线程下连接不足
        adapter = HTTPAdapter(pool_connections=5, pool_maxsize=5)
        session.mount('http://', adapter)
        session.mount('https://', adapter)

        total_records = 0
        pages_done = 0
        use_selenium_for_this_task = False

        for page in range(start_page, max_pages + 1):
            # 根据全局标志和当前任务状态决定获取方式
            if self.global_use_selenium or use_selenium_for_this_task:
                # 全局已启用Selenium 或 本任务已切换，直接使用Selenium
                job_list = self._fetch_with_selenium(city, keyword, page)
            else:
                # 先尝试requests
                job_list, need_selenium = self._fetch_with_requests(city, keyword, page, session)
                if need_selenium:
                    logging.info(f"任务 {task_key} 切换到Selenium模式")
                    use_selenium_for_this_task = True
                    # 设置全局标志（加锁保护）
                    with self._lock:
                        self.global_use_selenium = True
                    # 立即用Selenium重试当前页
                    job_list = self._fetch_with_selenium(city, keyword, page)

            if not job_list:
                logging.info(f"{task_key} 第{page}页无数据，停止翻页")
                break

            # 将数据放入队列
            for job in job_list:
                self.data_queue.put(job)

            total_records += len(job_list)
            pages_done += 1

            # 更新进度（仅当成功获取一页后）
            task_progress[task_key] = page
            self._save_state(state_file, completed_tasks, task_progress)

            logging.info(f"{task_key} 第{page}页 采集到 {len(job_list)} 条，累计 {total_records} 条")
            time.sleep(random.uniform(1, 2))  # 短暂延时，防止压力过大

        # 任务完成，标记为完成
        completed_tasks.add(task_key)
        if task_key in task_progress:
            del task_progress[task_key]
        self._save_state(state_file, completed_tasks, task_progress)

        return city, keyword, pages_done, total_records

    def batch_crawl_recruitment(self, city_list: List[str], key_list: List[str],
                                max_page_count: int = 3, save_file_path: str = None,
                                state_file: str = "crawl_state.json", max_workers: int = 5) -> dict:
        """
        多线程批量爬取
        :param city_list: 城市列表
        :param key_list: 关键词列表
        :param max_page_count: 每个任务最大翻页数
        :param save_file_path: 输出CSV文件路径
        :param state_file: 状态文件
        :param max_workers: 并发线程数
        :return: 各城市采集数量统计
        """
        if save_file_path is None:
            save_file_path = f"job_data_{time.strftime('%Y%m%d_%H%M%S')}.csv"

        # 启动写入线程
        self._start_writer(save_file_path)

        # 构建所有任务
        all_tasks = [(city, keyword) for city in city_list for keyword in key_list]

        # 加载状态，过滤已完成任务
        completed_tasks, _ = self._load_state(state_file)
        pending_tasks = [task for task in all_tasks if f"{task[0]}_{task[1]}" not in completed_tasks]

        logging.info(f"共 {len(all_tasks)} 个任务，待执行 {len(pending_tasks)} 个")

        city_stats = {city: 0 for city in city_list}
        total_records = 0

        # 使用线程池执行任务
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_task = {
                executor.submit(self._process_single_task, city, keyword, max_page_count, state_file): (city, keyword)
                for city, keyword in pending_tasks
            }

            for future in as_completed(future_to_task):
                city, keyword, pages_done, records = future.result()
                if records > 0:
                    city_stats[city] += records
                    total_records += records
                logging.info(f"任务 {city}-{keyword} 完成，共 {pages_done} 页，{records} 条")

        # 所有任务结束，通知写入线程停止
        self.data_queue.put(None)
        if self.writer_thread:
            self.writer_thread.join()

        logging.info(f"🎉 全部采集完成！总记录数: {total_records}，已保存至 {save_file_path}")
        return city_stats


def run_crawler():
    """爬虫执行入口"""
    TARGET_CITIES = [
        "北京", "上海", "天津", "重庆",
        "石家庄", "太原", "沈阳", "长春", "哈尔滨",
        "南京", "杭州", "合肥", "福州", "南昌", "济南",
        "郑州", "武汉", "长沙", "广州", "海口", "成都",
        "贵阳", "昆明", "西安", "兰州", "西宁",
        "呼和浩特", "南宁", "拉萨", "银川", "乌鲁木齐"
    ]
    SEARCH_KEYWORDS = ['计算机软件']

    crawler = RecruitmentSpider()

    logging.info("=" * 60)
    logging.info("启动应届生求职网全国招聘数据采集程序（多线程 + 断点续传 + WAF绕过）")
    logging.info("=" * 60)

    output_file = "全国招聘信息_2026.csv"
    state_file = "crawl_state.json"

    try:
        stats = crawler.batch_crawl_recruitment(
            city_list=TARGET_CITIES,
            key_list=SEARCH_KEYWORDS,
            max_page_count=100,      # 可根据需要调整
            save_file_path=output_file,
            state_file=state_file,
            max_workers=1            # 并发线程数
        )

        print("\n" + "=" * 70)
        print("📊 采集结果统计：")
        for city_name, count in stats.items():
            if count > 0:
                print(f"   {city_name}: {count} 条有效记录")
        print(f"\n💾 数据文件保存路径: {output_file}")
        print(f"📌 状态文件保存路径: {state_file}（下次运行将从中断处继续）")
        print("=" * 70)
    finally:
        crawler._close_driver()
        logging.info("Selenium驱动已关闭。")


if __name__ == "__main__":
    run_crawler()