# src/tools/web_tools.py
"""
外部工具调用模块
支持：Bilibili、Web of Science、通用网页爬虫
"""

import requests
import re
from bs4 import BeautifulSoup
from typing import Dict, List, Optional
from urllib.parse import urlparse

class WebTools:
    """网页工具类"""
    
    @staticmethod
    def fetch_webpage(url: str, max_length: int = 2000) -> Dict:
        """
        抓取网页内容并返回摘要
        
        Args:
            url: 网页地址
            max_length: 返回内容最大长度
        
        Returns:
            {"success": bool, "content": str, "title": str, "source_url": str}
        """
        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # 获取标题
            title = soup.find('title')
            title_text = title.text.strip() if title else "无标题"
            
            # 获取正文（优先 article 标签）
            article = soup.find('article')
            if article:
                text = article.get_text()
            else:
                # 移除 script 和 style
                for script in soup(["script", "style"]):
                    script.decompose()
                text = soup.get_text()
            
            # 清理空白
            text = re.sub(r'\s+', ' ', text).strip()
            
            return {
                "success": True,
                "title": title_text,
                "content": text[:max_length],
                "source_url": url
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "source_url": url
            }
    
    @staticmethod
    def search_bilibili(keyword: str, max_results: int = 5) -> List[Dict]:
        """
        搜索B站视频
        
        Args:
            keyword: 搜索关键词
            max_results: 返回结果数量
        
        Returns:
            [{"title": str, "bvid": str, "url": str, "author": str, "play": int}]
        """
        try:
            # B站搜索API
            url = f"https://api.bilibili.com/x/web-interface/search/all/v2?keyword={keyword}"
            headers = {
                "User-Agent": "Mozilla/5.0",
                "Referer": "https://www.bilibili.com"
            }
            response = requests.get(url, headers=headers, timeout=10)
            data = response.json()
            
            results = []
            if data.get('code') == 0:
                videos = data.get('data', {}).get('result', [])
                for item in videos:
                    if item.get('result_type') == 'video':
                        for video in item.get('data', [])[:max_results]:
                            results.append({
                                "title": video.get('title', '').replace('<em class="keyword">', '').replace('</em>', ''),
                                "bvid": video.get('bvid', ''),
                                "url": f"https://www.bilibili.com/video/{video.get('bvid', '')}",
                                "author": video.get('author', ''),
                                "play": video.get('play', 0),
                                "duration": video.get('duration', '')
                            })
            
            return results
        except Exception as e:
            return [{"error": str(e)}]
    
    @staticmethod
    def search_academic_papers(keyword: str, max_results: int = 5) -> List[Dict]:
        """
        搜索学术论文（使用 Crossref 免费API）
        
        Args:
            keyword: 搜索关键词
            max_results: 返回结果数量
        
        Returns:
            [{"title": str, "authors": list, "year": int, "url": str, "journal": str}]
        """
        try:
            url = f"https://api.crossref.org/works?query={keyword}&rows={max_results}"
            response = requests.get(url, timeout=10)
            data = response.json()
            
            results = []
            for item in data.get('message', {}).get('items', []):
                # 获取DOI链接
                doi = item.get('DOI', '')
                doi_url = f"https://doi.org/{doi}" if doi else ""
                
                results.append({
                    "title": item.get('title', [''])[0],
                    "authors": [f"{a.get('given', '')} {a.get('family', '')}".strip() 
                               for a in item.get('author', [])[:3]],
                    "year": item.get('published-print', {}).get('date-parts', [[0]])[0][0],
                    "journal": item.get('container-title', [''])[0],
                    "url": doi_url,
                    "doi": doi
                })
            
            return results
        except Exception as e:
            return [{"error": str(e)}]
    
    @staticmethod
    def search_web_of_science_similar(keyword: str, max_results: int = 5) -> List[Dict]:
        """
        模拟 Web of Science 检索（使用免费替代源）
        注意：真正的 WOS 需要订阅，这里使用 PubMed 作为替代
        """
        try:
            # 使用 PubMed API 作为替代
            url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term={keyword}&retmax={max_results}&format=json"
            response = requests.get(url, timeout=10)
            data = response.json()
            
            results = []
            # 获取详情
            for id_str in data.get('esearchresult', {}).get('idlist', []):
                summary_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id={id_str}&format=json"
                summary_resp = requests.get(summary_url, timeout=10)
                summary_data = summary_resp.json()
                
                article = summary_data.get('result', {}).get(id_str, {})
                results.append({
                    "title": article.get('title', ''),
                    "authors": article.get('authors', []),
                    "journal": article.get('source', ''),
                    "year": article.get('pubdate', '')[:4],
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{id_str}/",
                    "pmid": id_str
                })
            
            return results
        except Exception as e:
            return [{"error": str(e)}]


# 工具函数，供 Agent 调用
def fetch_url(url: str) -> Dict:
    """抓取网页内容"""
    return WebTools.fetch_webpage(url)

def search_bilibili(keyword: str) -> str:
    """搜索B站视频"""
    results = WebTools.search_bilibili(keyword)
    if not results:
        return "未找到相关视频"
    
    output = f"🔍 B站搜索「{keyword}」结果：\n\n"
    for i, r in enumerate(results, 1):
        output += f"{i}. 【{r.get('title', '未知')}】\n"
        output += f"   作者: {r.get('author', '未知')} | 播放: {r.get('play', 0)}\n"
        output += f"   链接: {r.get('url', '')}\n\n"
    return output

def search_academic_papers(keyword: str) -> str:
    """搜索学术论文（返回纯文本）"""
    results = WebTools.search_academic_papers(keyword)
    if not results or results[0].get('error'):
        return "未找到相关论文"
    
    output = f"📚 学术论文搜索「{keyword}」结果：\n\n"
    for i, r in enumerate(results, 1):
        # 确保 url 是纯文本，不是 HTML
        paper_url = r.get('url', '无')
        # 如果 url 包含 HTML 标签，提取纯文本 URL
        if paper_url.startswith('<a'):
            import re
            match = re.search(r'href="([^"]+)"', paper_url)
            if match:
                paper_url = match.group(1)
        
        output += f"{i}. **{r.get('title', '未知')}**\n"
        output += f"   作者: {', '.join(r.get('authors', []))}\n"
        output += f"   期刊: {r.get('journal', '')} ({r.get('year', '')})\n"
        output += f"   链接: {paper_url}\n\n"  # 纯文本 URL
    return output