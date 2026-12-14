"""Produce a self-contained synthetic corpus for calibration and functional tests."""
import json
from pathlib import Path

groups = {
    "library":("社区图书馆","借阅室 自习区 儿童阅览室 地方文献区 盲文书架 旧刊库 流动书车 电子目录",
               "借还记录 馆藏分类 阅读活动 预约时段 书目索引 归还日期 读者留言 副本编号"),
    "garden":("城市植物园","兰花房 蕨类馆 荷花池 山茶园 藤本长廊 温室 苔藓角 鸟类观察站",
              "花期记录 样方编号 浇水时间 访客路线 枝叶颜色 栽培笔记 气温变化 展牌文字"),
    "museum":("地方博物馆","陶瓷展厅 版画区 民俗馆 手稿室 丝绸展厅 旧城模型厅 乐器展区 漆器展厅",
              "入藏编号 展品年代 讲解时间 修复记录 展柜位置 导览编号 影像资料 观众反馈")
}
with Path('synthetic.jsonl').open('w',encoding='utf8') as f:
    for group,(site,locations,fields) in groups.items():
        places=locations.split()
        terms=fields.split()
        for i in range(16):
            title=places[i%8]
            rows=[f"这是{site}的模拟工作记录。第{i+1}期以{title}为主题，请归纳各项变化，并辨别不同区域的记录。"]
            for k in range(12):
                a=terms[(i+k*3)%8]
                b=terms[(i*3+k+1)%8]
                n=(i+1)*(k+2)
                rows.append(f"本月第{k+1}次巡查从{title}出发，随后前往{places[(i+k+2)%8]}。"
                            f"工作人员核对{a}时发现，新表收录{n+7}项，上次的清单中只有{n+2}项。"
                            f"另外，关于{b}的说明已按时间重新排列，旧编号保留在附页。")
            print(json.dumps(dict(cap=group,prompt='\n'.join(rows)),ensure_ascii=False),file=f)
