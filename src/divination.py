# 占卜Agent
# 实现六爻起卦 + LLM解卦

import json
import random
from datetime import datetime
from zoneinfo import ZoneInfo
import sxtwl

def get_ganzhi(dt):
    day = sxtwl.fromSolar(dt.year, dt.month, dt.day)
    # 年干支
    year_gz = day.getYearGZ()
    # 月干支
    month_gz = day.getMonthGZ()
    # 日干支
    day_gz = day.getDayGZ()
    # 时干支
    hour_gz = day.getHourGZ(dt.hour)

    tg = "甲乙丙丁戊己庚辛壬癸"
    dz = "子丑寅卯辰巳午未申酉戌亥"

    return {
        "year": tg[year_gz.tg] + dz[year_gz.dz],
        "month": tg[month_gz.tg] + dz[month_gz.dz],
        "day": tg[day_gz.tg] + dz[day_gz.dz],
        "hour": tg[hour_gz.tg] + dz[hour_gz.dz]
    }
    
def sholve_coins():
    coins = [random.choice([2, 3]) for _ in range(3)]
    total = sum(coins)
        
    if total == 6:
        return {"value": "0", "changing": True}
    elif total == 7:
        return {"value": "1", "changing": False}
    elif total == 8:
        return {"value": "0", "changing": False}
    elif total == 9:
        return {"value": "1", "changing": True}

def generate_divination():
    # 六次随机数决定卦象
    lines = ""
    changed_lines = ""
    for _ in range(6):
        res = sholve_coins()
        lines = res["value"] + lines
        changed_lines = res["value"] + changed_lines
        if res["changing"]:
            changed_lines = ('1' if changed_lines[0] == '0' else '0') + changed_lines[1:]
    
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    ganzhi = get_ganzhi(now)
    now = now.strftime("%Y-%m-%d %H:%M:%S")
    return lines, changed_lines, now, ganzhi



def main():
    with open("/home/franxx/agent-pj/data/trigrams.json", "r") as f:
        trigrams = json.load(f)
        hexagrams = trigrams["hexagrams"]
        
    with open("/home/franxx/agent-pj/data/shiying.json", "r") as f:
        data = json.load(f)
        shiying = data["shiying"]
        yao_mapping = data["mapping"]
        palace_index = {}
        for k, v in shiying.items():
            if v["shi"] == 6:
                palace_index[v["palace"]] = k
        
    with open("/home/franxx/agent-pj/data/najia.json", "r") as f:
        najia = json.load(f)["najia"]
        
    with open("/home/franxx/agent-pj/data/liuliu.json", "r") as f:
        data = json.load(f)
        liuqin = data["liuqin"]
        liushen = data["liushen"]
        
    lines, changed_lines, now, now_gz = generate_divination()
    
    this_gram = shiying[lines]
    this_ganzhi = najia[lines]['ganzhi']
    this_liuqin = liuqin[this_gram['palace'][-1]]
    this_liushen = liushen[now_gz['day'][0]]
    
    line_list = []
    for i in range(6):
        line_info = {
            "序号": 6 - i,
            "爻位": yao_mapping[i],
            "爻值": '阳' if lines[i] == '1' else '阴',
            "是否世爻": this_gram['shi'] == 6 - i,
            "是否应爻": (this_gram['shi'] + 2) % 6 + 1 == 6 - i,
            "是否变爻": lines[i] != changed_lines[i],
            "干支": this_ganzhi[i],
            "六亲": this_liuqin[this_ganzhi[i][-1]],
            "六神": this_liushen[i],
            "伏藏": None
        }
        line_list.append(line_info)
    
    # 求伏藏，本卦中没有出现的五行要从本宫卦中找，将本宫卦对应位置的爻的干支和六亲放在本卦对应爻位的“伏藏”字段中
    major_palace_lines = palace_index[this_gram['palace']]
    major_ganzhi = najia[major_palace_lines]['ganzhi']
    present_liuqin = [line_list[i]['六亲'] for i in range(6)]
    for i in range(6):
        if this_liuqin[major_ganzhi[i][-1]] not in present_liuqin:
            line_list[i]['伏藏'] = {
                "干支": major_ganzhi[i],
                "六亲": this_liuqin[major_ganzhi[i][-1]]
            }
        
    origin_hexagram = {
        "卦名": this_gram['full_name'],
        "卦宫": {
            "名称": this_gram['palace'][:2],
            "类型": this_gram['type'],
            "五行": this_gram['palace'][2:]
        },
        "六爻": line_list,
        "世爻": {
            "序号": this_gram['shi'],
            "爻位": yao_mapping[6 - this_gram['shi']]
        },
        "应爻": {
            "序号": (this_gram['shi'] + 2) % 6 + 1,
            "爻位": yao_mapping[6 - ((this_gram['shi'] + 2) % 6 + 1)]
        }
    }
    
    changed_hexagram = None
    if changed_lines != lines:
        changed_gram = shiying[changed_lines]
        changed_ganzhi = najia[changed_lines]['ganzhi']
        changed_liuqin = this_liuqin
        changed_liushen = this_liushen
        
        changed_line_list = []
        for i in range(6):
            line_info = {
                "序号": 6 - i,
                "爻位": yao_mapping[i],
                "爻值": '阳' if changed_lines[i] == '1' else '阴',
                "是否世爻": line_list[i]["是否世爻"],
                "是否应爻": line_list[i]["是否应爻"],
                "干支": changed_ganzhi[i],
                "六亲": changed_liuqin[changed_ganzhi[i][-1]],
                "六神": changed_liushen[i]
            }
            changed_line_list.append(line_info)
            
        changed_hexagram = {
            "卦名": changed_gram['full_name'],
            "卦宫": {
                "名称": changed_gram['palace'][:2],
                "类型": changed_gram['type'],
                "五行": changed_gram['palace'][2:]
            },
            "六爻": changed_line_list,
            "世爻": origin_hexagram["世爻"],
            "应爻": origin_hexagram["应爻"]
        }
    
    complete_divination = {
        "问题": "",
        "时间": {
            "公历": now,
            "农历": {
                "年": now_gz["year"],
                "月": now_gz["month"],
                "日": now_gz["day"],
                "时": now_gz["hour"]
            }
        },
        "本卦": origin_hexagram,
        "变卦": changed_hexagram,
        "变爻序号": [(6 - i) for i in range(6) if lines[i] != changed_lines[i]]
    }
    
    return complete_divination

if __name__ == "__main__":
    divination = main()
    print(json.dumps(divination, ensure_ascii=False, indent=2))