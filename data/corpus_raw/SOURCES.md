# 新增语料来源记录

## 朱生豪《仲夏夜之梦》白话中文

- **来源**：维基文库 `莎士比亞戲劇全集 (朱生豪)/仲夏夜之夢`，五幕全部
- **获取方式**：老板在本机用浏览器逐幕「打印为 PDF」，打包为 `莎翁.zip` 上传
- **版权**：公版（朱生豪 1944 年逝世，中国作者终身+50 年，1994 年底到期）
- **文本处理**：pdftotext 提取 → `clean_zhushaowen.py` 清洗（去网页导航/注释/硬换行）
- **成品**：`zhushaowen_midsummer.txt`，28153 中文字，繁体白话
- **用途**：白话中文语料，对照实验 `train_baihua.py`（治「文言拼贴」）

## 朱生豪全集第 1 辑扫描 PDF（备用）

- **来源**：Wikimedia Commons `SSID-11392442`（世界书局 1947 年原版扫描）
- **文件**：`zhushaowen_vol1.pdf`，24MB，849 页，公版
- **状态**：纯扫描图片无文字层，竖排繁体本地 OCR 不可用；已由上面的网页 PDF 替代
- **备注**：维基文库仅有第一辑目录、实际只有仲夏夜之梦有正文，其余红链

## 理雅各英译《易经》（James Legge, 1899）

- **来源**：sacred-texts.com `The I Ching`（Sacred Books of the East vol. 16, 1899）
- **获取方式**：老板在本机用浏览器逐页存为 `.mht`（Blink 网页存档），
  88 页打包为 `英译易经.zip` 上传至资料库（node: k9tWhcgKCBI8xG5bV6y5iR）
- **版权**：公版（Legge 1897 年逝世，译本 1899 年出版）
- **文本处理**：`extract_yijing_en.py` 从 .mht 提取正文（BeautifulSoup +
  全大写 HEXAGRAM 标题定位 + 去导航/广告）
- **成品**：`input_en_yijing.txt`，235992 字符，41824 英文词，3837 唯一词
- **卦概念词覆盖**：hexagram 372 / trigram 123 / firm and correct 45（主语料全是 0）
- **用途**：英文语料，对照实验 `train_yijing_en.py`（治「英文侧不认识卦」）

