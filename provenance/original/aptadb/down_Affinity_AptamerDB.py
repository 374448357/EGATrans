import os, sys
import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup

''' 从AptamerDBdownload数据，亲合力或者image'''
def download_file(url, filename):
    # 发送GET请求
    response = requests.get(url)
    # 确保请求成功
    if response.status_code == 200:
        # 将内容写入文件
        with open(filename, 'wb') as f:
            f.write(response.content)
        print(f"文件已下载到 {filename}")
    else:
        print("下载失败：", response.status_code)


def fetch_body_content(url):
    # 发送HTTP GET请求
    response = requests.get(url)
    # 检查请求是否成功
    if response.status_code == 200:
        # 解析HTML内容
        soup = BeautifulSoup(response.text, 'html.parser')
        # 提取body部分的内容
        body_content = soup.body.prettify()  # 如果你想要格式化的HTML
        # 或者如果你只想要body内的文本（不包括标签）
        # body_content = soup.body.get_text(strip=True)

        tds = soup.findAll('td', class_='interaction-grid-small')
        Affinity = tds[4].text.strip()
        return Affinity
    else:
        return f"请求失败，状态码：{response.status_code}"

df = pd.read_csv('interaction.csv', encoding='cp1252')
save_dir = 'interaction_affinity.csv'
for index, raw in df.iterrows():
    aptamer_name = raw['Sequence']
    Interaction_ID = raw['Index']
    url = f'http://lmmd.ecust.edu.cn/aptadb/result.php?id={Interaction_ID}'
    # filename = url.rsplit('/',1)[1]
    Affinity = fetch_body_content(url)
    print(Affinity)
    df.loc[index, 'Affinity'] = Affinity
df.to_csv(save_dir, index=False)