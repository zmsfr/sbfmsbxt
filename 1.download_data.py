# -*- coding: utf-8 -*-
"""
1.download_data.py —— 书本封面图片采集（百度图片异步 JSON 接口）

功能：
    按 5 个书封类别（文学/科技/历史/艺术/教育）抓取图片，
    保存到 ./book_images/<类别名>/ 目录下。

运行：
    python 1.download_data.py

检查点：
    ./book_images/{文学,科技,历史,艺术,教育}/  每类若干张 .jpg

说明：
    - 单文件独立运行，不依赖其他脚本。
    - 接口参数以 2026-11 实测版本为准（ala=0&nojc=0&newReq=1）。
      百度随时可能调整，若抓取 0 张，请按文档重新抓包 acjson 接口。
    - 图片直链优先取 thumburl（缩略图，稳定、无防盗链），训练足够用。
"""

import os
import time
import requests

# ===================== 统一配置 =====================
DATA_DIR = "./book_images"                 # 原始数据根目录

# 类别 -> 搜索关键词。类别名即文件夹名，也是最终分类标签。
CATEGORY_KEYWORDS = {
    "文学": "文学书籍封面",
    "科技": "科技书籍封面",
    "历史": "历史书籍封面",
    "艺术": "艺术书籍封面",
    "教育": "教育书籍封面",
}

MAX_PAGES = 5          # 每类抓取页数（每页约 30 条）
PAGE_INTERVAL = 1.5    # 翻页间隔（秒），防反爬
IMAGE_INTERVAL = 0.3   # 单张间隔（秒）

# 百度图片 acjson 接口模板（新版，data 为 dict，图片在 data['images']）
URL_TEMPLATE = (
    "https://image.baidu.com/search/acjson"
    "?tn=resultjson_com&word={word}&pn={pn}&rn=30"
    "&ala=0&nojc=0&newReq=1"
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/116.0.0.0 Safari/537.36"
    ),
    "Referer": "https://image.baidu.com/search/index?tn=baiduimage&word=",
    "X-Requested-With": "XMLHttpRequest",
}


def fix_image_url(url):
    """修复图片链接：补协议头，http 强制改 https。"""
    if not url:
        return None
    url = url.strip()
    if url.startswith("//"):
        return "https:" + url
    if url.startswith("http://"):
        return "https://" + url[len("http://"):]
    if url.startswith("https://"):
        return url
    return None


def get_image_urls(word, page):
    """请求一页并解析出图片直链列表。"""
    pn = page * 30  # pn 是偏移量，不是页码
    url = URL_TEMPLATE.format(word=requests.utils.quote(word), pn=pn)
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        payload = resp.json()
    except Exception as exc:
        print(f"  [警告] 第 {page + 1} 页请求/解析失败：{exc}")
        return []

    if payload.get("antiFlag") or "Forbid" in str(payload.get("message", "")):
        print("  [警告] 被反爬拦截，请降低频率或重新抓包接口参数")
        return []

    data = payload.get("data") or {}
    # 新版 data 是 dict，图片在 data['images']；兼容旧版 data 为 list
    if isinstance(data, dict):
        items = data.get("images") or []
    else:
        items = data

    urls = []
    for item in items:
        if not isinstance(item, dict):
            continue
        raw = (item.get("thumburl") or item.get("objurl")
               or item.get("hoverURL") or item.get("objURL"))
        fixed = fix_image_url(raw)
        if fixed:
            urls.append(fixed)
    return urls


def download_image(img_url, save_path):
    """下载单张图片，只保存真正的图片文件。返回是否成功。"""
    try:
        resp = requests.get(
            img_url,
            headers={"User-Agent": HEADERS["User-Agent"]},
            stream=True,
            timeout=10,
        )
        if resp.status_code != 200:
            return False
        if "image" not in resp.headers.get("Content-Type", ""):
            return False  # 过滤 HTML 报错页
        with open(save_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024):
                if chunk:
                    f.write(chunk)
        return True
    except Exception:
        return False


def crawl_category(category, keyword, max_pages):
    """抓取单个类别的图片。"""
    save_dir = os.path.join(DATA_DIR, category)
    os.makedirs(save_dir, exist_ok=True)

    # 从 1 开始编号；重复运行会覆盖同名旧图
    counter = 1
    print(f"\n开始爬取「{category}」图片（关键词：{keyword}）...")

    for page in range(max_pages):
        image_urls = get_image_urls(keyword, page)
        if not image_urls:
            print(f"  第 {page + 1} 页无有效链接，停止该类别抓取")
            break

        page_success = 0
        for img_url in image_urls:
            save_name = f"{category}_{counter}.jpg"
            save_path = os.path.join(save_dir, save_name)
            if download_image(img_url, save_path):
                page_success += 1
                counter += 1
            time.sleep(IMAGE_INTERVAL)

        print(f"  第 {page + 1} 页完成，保存 {page + 1} 页累计 {counter} 张（本页 +{page_success}）")
        time.sleep(PAGE_INTERVAL)

    print(f"「{category}」爬取完成，共下载 {counter - 1} 张图片")
    return counter - 1


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    print("=" * 50)
    print("开始采集书本封面图片（共 5 类）")
    print("=" * 50)

    total = 0
    for category, keyword in CATEGORY_KEYWORDS.items():
        total += crawl_category(category, keyword, MAX_PAGES)

    print("\n" + "=" * 50)
    print(f"所有书本封面图片采集完成！共下载 {total} 张")
    print(f"图片保存在 ./{DATA_DIR}/ 目录下")
    if total == 0:
        print("[提示] 若一张都没下载到，多半是百度接口参数已失效，请按文档重新抓包。")


if __name__ == "__main__":
    main()
