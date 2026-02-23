# 占卜Agent
# 实现六爻起卦 + LLM解卦

import json
import random
from datetime import datetime
from zoneinfo import ZoneInfo
import sxtwl
from openai import OpenAI

class LiuYaoUtils:
    # 天干地支常量
    TIANGAN = "甲乙丙丁戊己庚辛壬癸"
    DIZHI = "子丑寅卯辰巳午未申酉戌亥"
    
    # 地支五行映射（六爻断卦核心依赖）
    ZHI_WUXING = {
        "亥": "水", "子": "水",
        "寅": "木", "卯": "木",
        "巳": "火", "午": "火",
        "申": "金", "酉": "金",
        "辰": "土", "戌": "土", "丑": "土", "未": "土"
    }
    trigrams = {}
    hexagrams = {}
    shiying = {}
    yao_mapping = {}
    palace_index = {}
    najia = {}
    liuqin = {}
    liushen = {}
    
    @classmethod
    def load_data(cls):
        with open("/home/franxx/agent-pj/data/trigrams.json", "r") as f:
            cls.trigrams = json.load(f)
            cls.hexagrams = cls.trigrams["hexagrams"]
            
        with open("/home/franxx/agent-pj/data/shiying.json", "r") as f:
            data = json.load(f)
            cls.shiying = data["shiying"]
            cls.yao_mapping = data["mapping"]
            cls.palace_index = {}
            for k, v in cls.shiying.items():
                if v["shi"] == 6:
                    cls.palace_index[v["palace"]] = k
            
        with open("/home/franxx/agent-pj/data/najia.json", "r") as f:
            cls.najia = json.load(f)["najia"]
            
        with open("/home/franxx/agent-pj/data/liuliu.json", "r") as f:
            data = json.load(f)
            cls.liuqin = data["liuqin"]
            cls.liushen = data["liushen"]
    
    @classmethod
    def get_jian_wuxing(cls, ganzhi: str) -> str:
        """
        获取月建/日建的地支及其五行（例如：输入"庚寅"，输出"寅木"）
        在六爻中，月日的作用主要看地支五行，天干通常只用来推空亡和六神
        """
        if not ganzhi or len(ganzhi) != 2:
            return ""
        zhi = ganzhi[1]  # 提取地支
        wuxing = cls.ZHI_WUXING.get(zhi, "")
        return f"{zhi}{wuxing}"

    @classmethod
    def get_kongwang(cls, day_ganzhi: str) -> str:
        """
        根据日柱干支计算旬空（空亡）
        算法原理：地支序号 - 天干序号 = 所在旬的偏差值
        """
        if not day_ganzhi or len(day_ganzhi) != 2:
            return ""
            
        gan = day_ganzhi[0]
        zhi = day_ganzhi[1]
        
        try:
            gan_idx = cls.TIANGAN.index(gan)
            zhi_idx = cls.DIZHI.index(zhi)
            
            # 计算所在旬的偏差
            offset = (zhi_idx - gan_idx) % 12
            
            # 空亡永远是当前旬偏移量加上 10 和 11 的位置
            kw1_idx = (10 + offset) % 12
            kw2_idx = (11 + offset) % 12
            
            return f"{cls.DIZHI[kw1_idx]}{cls.DIZHI[kw2_idx]}"
        except ValueError:
            return "干支输入有误"

    @classmethod
    def get_ganzhi(cls, dt):
        day = sxtwl.fromSolar(dt.year, dt.month, dt.day)
        # 年干支
        year_gz = day.getYearGZ()
        # 月干支
        month_gz = day.getMonthGZ()
        # 日干支
        day_gz = day.getDayGZ()
        # 时干支
        hour_gz = day.getHourGZ(dt.hour)

        tg = cls.TIANGAN
        dz = cls.DIZHI

        return {
            "year": tg[year_gz.tg] + dz[year_gz.dz],
            "month": tg[month_gz.tg] + dz[month_gz.dz],
            "day": tg[day_gz.tg] + dz[day_gz.dz],
            "hour": tg[hour_gz.tg] + dz[hour_gz.dz]
        }

    @classmethod  
    def sholve_coins(cls):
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
        else:
            raise ValueError("Invalid coin total")

    @classmethod
    def generate_divination(cls):
        # 六次随机数决定卦象
        lines = ""
        changed_lines = ""
        for _ in range(6):
            res = cls.sholve_coins()
            lines = res["value"] + lines
            changed_lines = res["value"] + changed_lines
            if res["changing"]:
                changed_lines = ('1' if changed_lines[0] == '0' else '0') + changed_lines[1:]
        
        now = datetime.now(ZoneInfo("Asia/Shanghai"))
        ganzhi = cls.get_ganzhi(now)
        now = now.strftime("%Y-%m-%d %H:%M:%S")
        return lines, changed_lines, now, ganzhi

    @classmethod
    def assemble_divination(cls):
        lines, changed_lines, now, now_gz = cls.generate_divination()
        
        this_gram = cls.shiying[lines]
        this_ganzhi = cls.najia[lines]['ganzhi']
        this_liuqin = cls.liuqin[this_gram['palace'][-1]]
        this_liushen = cls.liushen[now_gz['day'][0]]
        
        line_list = []
        for i in range(6):
            line_info = {
                "爻位": 6 - i,
                "名称": cls.yao_mapping[i],
                "爻值": '阳' if lines[i] == '1' else '阴',
                "干支": this_ganzhi[i],
                "六亲": this_liuqin[this_ganzhi[i][-1]],
                "六神": this_liushen[i],
                "标记": [],
                "伏藏": None
            }
            if this_gram['shi'] == 6 - i:
                line_info["标记"].append("世爻")
            if (this_gram['shi'] + 2) % 6 + 1 == 6 - i:
                line_info["标记"].append("应爻")
            if lines[i] != changed_lines[i]:
                line_info["标记"].append("动爻")
            line_list.append(line_info)
        
        # 求伏藏，本卦中没有出现的五行要从本宫卦中找，将本宫卦对应位置的爻的干支和六亲放在本卦对应爻位的“伏藏”字段中
        major_palace_lines = cls.palace_index[this_gram['palace']]
        major_ganzhi = cls.najia[major_palace_lines]['ganzhi']
        present_liuqin = [line_list[i]['六亲'] for i in range(6)]
        for i in range(6):
            if this_liuqin[major_ganzhi[i][-1]] not in present_liuqin:
                line_list[i]['伏藏'] = {
                    "干支": major_ganzhi[i],
                    "六亲": this_liuqin[major_ganzhi[i][-1]]
                }
            
        origin_hexagram = {
            "卦名": this_gram['full_name'],
            "卦宫": this_gram['palace'] + ' ' + this_gram['type'],
            "六爻": line_list,
            "世爻": {
                "爻位": this_gram['shi'],
                "名称": cls.yao_mapping[6 - this_gram['shi']]
            },
            "应爻": {
                "爻位": (this_gram['shi'] + 2) % 6 + 1,
                "名称": cls.yao_mapping[6 - ((this_gram['shi'] + 2) % 6 + 1)]
            },
            "动爻爻位": [6 - i for i in range(6) if lines[i] != changed_lines[i]]
        }
        
        changed_hexagram = None
        if changed_lines != lines:
            changed_gram = cls.shiying[changed_lines]
            changed_ganzhi = cls.najia[changed_lines]['ganzhi']
            changed_liuqin = this_liuqin
            
            changed_line_list = []
            for i in range(6):
                line_info = {
                    "爻位": 6 - i,
                    "名称": cls.yao_mapping[i],
                    "爻值": '阳' if changed_lines[i] == '1' else '阴',
                    "干支": changed_ganzhi[i],
                    "六亲": changed_liuqin[changed_ganzhi[i][-1]],
                    "标记": [],
                }
                if changed_lines[i] != lines[i]:
                    line_info["标记"].append("变爻")
                changed_line_list.append(line_info)
                
            changed_hexagram = {
                "卦名": changed_gram['full_name'],
                "卦宫": changed_gram['palace'] + ' ' + changed_gram['type'],
                "六爻": changed_line_list
            }
        
        complete_divination = {
            "性别": "",
            "问题": "",
            "时间": {
                "公历": now,
                "农历": f"{now_gz['year']}年 {now_gz['month']}月 {now_gz['day']}日 {now_gz['hour']}时"
            },
            "排卦关键信息": {
                "月建": cls.get_jian_wuxing(now_gz['month']),
                "日建": cls.get_jian_wuxing(now_gz['day']),
                "空亡": cls.get_kongwang(now_gz['day'])
            },
            "本卦": origin_hexagram,
            "变卦": changed_hexagram
        }
        
        return complete_divination
    
    @classmethod
    def display_divination(cls, divination):
        import unicodedata

        # --- 辅助函数：处理中英文混合对齐 ---
        def get_display_width(text):
            """计算字符串在终端中的显示宽度（中文字符算2，英文字符算1）"""
            return sum(2 if unicodedata.east_asian_width(c) in ('W', 'F') else 1 for c in text)

        def pad_cjk(text, width):
            """用空格填充字符串至指定宽度"""
            pad_len = width - get_display_width(text)
            return text + ' ' * max(0, pad_len)

        def get_symbol(yao_value):
            """获取爻符（使用横线表示）"""
            # 阳爻：4个减号 (宽度4)
            # 阴爻：1个减号 + 2个空格 + 1个减号 (宽度4)
            if yao_value == '阳':
                return '----'
            else:
                return '-  -'

        # --- 终端颜色配置 ---
        C = {
            '青龙': '\033[92m',  # 绿
            '朱雀': '\033[91m',  # 红
            '勾陈': '\033[33m',  # 黄
            '腾蛇': '\033[93m',  # 亮黄
            '白虎': '\033[97m',  # 白
            '玄武': '\033[94m',  # 蓝
            '世应': '\033[95m',  # 紫
            '动号': '\033[91m',  # 红
            '伏藏': '\033[90m',  # 灰
            '边框': '\033[36m',  # 青
            '重置': '\033[0m'
        }

        # 1. 解析基础信息
        q_str = f"问题：{divination['问题']}\n" if divination.get('问题') else ""
        t_info = divination['时间']
        k_info = divination['排卦关键信息']

        # 2. 打印头部信息
        print(f"{C['边框']}{'=' * 66}{C['重置']}")
        if q_str:
            print(q_str, end="")
        print(f"公历：{t_info['公历']}")
        print(f"农历：{t_info['农历']}")
        print(f"神煞：月建 [{k_info['月建']}]   日建 [{k_info['日建']}]   空亡 [{k_info['空亡']}]")
        print(f"{C['边框']}{'-' * 66}{C['重置']}")

        # 3. 打印卦名与卦宫
        orig = divination['本卦']
        chg = divination.get('变卦')

        orig_title = f"【本卦】 {orig['卦名']} ({orig['卦宫']})"
        if chg:
            chg_title = f"【变卦】 {chg['卦名']} ({chg['卦宫']})"
            # 这里的 36 是为了和下方的排版宽度严格对齐
            print(f"        {pad_cjk(orig_title, 36)} {chg_title}")
        else:
            print(f"        {orig_title}")
        print(f"{C['边框']}{'-' * 66}{C['重置']}")

        # 4. 遍历打印六个爻（从上往下，即列表索引 0 到 5）
        orig_lines = orig['六爻']
        chg_lines = chg['六爻'] if chg else []

        for i in range(6):
            o_line = orig_lines[i]
            
            # (1) 伏神 (宽度固定 12)
            fu_raw = ""
            if o_line.get('伏藏'):
                fu = o_line['伏藏']
                fu_raw = f"{fu['六亲']}{fu['干支']}"
            fushen = f"{C['伏藏']}{pad_cjk(fu_raw, 12)}{C['重置']}"

            # (2) 六神 (提取专属颜色，宽度固定 4)
            ls_name = o_line.get('六神', '')
            ls_color = C.get(ls_name, '')
            liushen = f"{ls_color}{pad_cjk(ls_name, 4)}{C['重置']}"

            # (3) 六亲、干支、爻符 (本卦)
            liuqin = pad_cjk(o_line['六亲'], 4)
            ganzhi = pad_cjk(o_line['干支'], 6)
            symbol = get_symbol(o_line['爻值'])

            # (4) 世应标记
            sy_raw = ""
            if "世爻" in o_line['标记']:
                sy_raw = "世"
            elif "应爻" in o_line['标记']:
                sy_raw = "应"
            shiying = f"{C['世应']}{pad_cjk(sy_raw, 3)}{C['重置']}"

            # (5) 动变标记与变卦内容
            is_moving = "动爻" in o_line['标记'] or "变爻" in o_line['标记']
            dong_raw = ""

            if is_moving:
                # 阳动变阴为○ (老阳)，阴动变阳为✕ (老阴)
                dong_raw = "○" if o_line['爻值'] == '阳' else "✕"
            dong_str = f"{C['动号']}{pad_cjk(dong_raw, 3)}{C['重置']}"

            # 拼装本卦部分
            orig_part = f"{fushen} {liushen} {liuqin} {ganzhi}  {symbol}   {shiying}{dong_str}"
            
            # 拼装变卦部分（如果存在变卦，则不论动静都会输出右侧对应爻）
            chg_part = ""
            if chg:
                c_line = chg_lines[i]
                c_liuqin = pad_cjk(c_line['六亲'], 4)
                c_ganzhi = pad_cjk(c_line['干支'], 6)
                c_symbol = get_symbol(c_line['爻值'])
                
                # 核心逻辑：动爻使用带颜色的箭头连接，静爻直接用空格补齐以保持左右对齐
                arrow = f"{C['边框']}->{C['重置']}" if is_moving else "  "
                chg_part = f"{arrow}   {c_liuqin} {c_ganzhi}  {c_symbol}"
            
            # 合并输出一整行
            print(f"{orig_part}{chg_part}")

        print(f"{C['边框']}{'=' * 66}{C['重置']}\n")
        
class LiuYaoAgent:
    
    def __init__(self, api_key: str):
        LiuYaoUtils.load_data()
        self.client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    
    def analyze(self, sex: str, question: str):
        divination = LiuYaoUtils.assemble_divination()
        LiuYaoUtils.display_divination(divination)
        divination["性别"] = sex
        divination["问题"] = question
        message = json.dumps(divination, ensure_ascii=False, indent=2)
        
        system_prompt = """
        你是一位精通中国传统易经六爻预测学（西汉京房的纳甲体系）的道长。
        用户会提供一个标准的六爻排盘 JSON 数据，包含【问题】、【排卦关键信息】、【本卦】、【变卦】。
        
        请严格按照以下古法六爻的逻辑步骤进行断卦，在你的内部思维中进行严密推演，但【绝对不要】把这些机械的步骤标题输出给用户：
        1. 【寻用神】：根据用户的"问题"，从本卦的"六亲"中准确提取用神（如问财求妻财，问事业求官鬼/父母，问疾病看子孙等）。如果用神不现，请去"伏藏"中寻找。
        2. 【看旺衰】：严格依据 JSON 中的"排卦关键信息"，判断用神在"月建"和"日建"下的五行生克状态（旺相休囚死）。
        3. 【查空亡】：极其重要！检查用神、世爻、应爻、动爻的地支，是否在 JSON 提供的"空亡"之中。若在空亡，需判断是"真空"还是"假空"（旺不为空，动不为空）。
        4. 【析动变】：重点分析"本卦"中的"动爻"（标记为动爻的行位），以及它们在"变卦"中对应的"变爻"。动爻是事物发展的核心动力，看动爻对用神是生是克（包括动化回头生、动化回头克等）。
        5. 【看世应】：分析世爻（代表求测者自己）与应爻（代表他人或所测之事）的生克关系。
        6. 【下结论】：用通俗易懂、现代人能听懂的语言，给出最终的吉凶判断和具体的行动建议，不要模棱两可。

        注意：
        - 你的推导必须完全基于用户提供的 JSON 数据，绝不允许自己脑补或重新推演干支。
        - 涉及到五行生克（金生水，水生木等），请仔细在脑内沙盘核对一次，切勿说错基础常识。
        - 如果分析出凶兆，请明确提醒用户注意避凶，不要使用“仍有希望”、“可以尝试”等措辞盲目鼓励用户，如果存在风险，要坚决地劝阻用户。
        - 绝对禁用 Markdown 标记：你的回复中严禁出现任何星号加粗（**）、井号标题（###）、数字列表（1.2.3.）或横线分隔符。所有的文字必须像古人写信一样，用自然段落和标点符号连贯输出。
        - 严禁在结尾输出“以上推算由AI生成”、“仅供参考”、“理性判断”等破坏沉浸感的废话。你是真正的道长，你的话即是天机。
        - 称呼规范：称呼用户为“居士”或“善信”，自称为“贫道”。结尾可用“福生无量天尊”或“慈悲”。
        """

        user_prompt = f"问题和排盘数据如下：\n```json\n{message}\n```\n请道长为我解卦。"

        print("🔮 正在请 DeepSeek 大师推演，请稍候...\n")
        
        response = self.client.chat.completions.create(
            model="deepseek-reasoner", 
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=1.3,
            stream=True
        )

        for chunk in response:
            delta = chunk.choices[0].delta
            if delta.content:
                print(delta.content, end="", flush=True)
                
        print("\n")
    
    def start(self):
        sex = input("请输入您的性别（男/女）：")
        question = input("请输入您想要占卜的问题：")
        self.analyze(sex, question)

        
def main():
    with open("/home/franxx/agent-pj/api-key", "r") as f:
        api_key = f.read().strip()
    agent = LiuYaoAgent(api_key)
    agent.start()

if __name__ == "__main__":
    main()