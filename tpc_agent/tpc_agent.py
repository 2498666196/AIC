import sys
import os
import time
import json
import re
import psutil
import gc
import torch
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta

sys.path.append("./../../../")
project_root_path = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

if project_root_path not in sys.path:
    sys.path.insert(0, project_root_path)

from agent.base import BaseAgent
from .rag_retriever import RAGRetriever
from .planning_validators import PlanningValidators, TransportValidator, BudgetValidator, DistanceValidator
from .poi_selector import StrictPOISelector
from .transport_generator import StrictTransportGenerator
from .planning_context import PlanningContext, UsedPOIs, AccumulatedCosts
from .day_planners import FirstDayPlanner, MiddleDayPlanner, LastDayPlanner
from .utils import TimeUtils, CostCalculator, DistanceUtils


class TPCAgent(BaseAgent):
    def __init__(self, **kwargs):
        super().__init__(name="TPCAgent", **kwargs)
        
        # 初始化RAG检索器
        print("初始化RAG检索器...")
        self.rag_retriever = RAGRetriever()
        print("RAG检索器初始化完成")
        
        # 显存监控设置
        self.memory_threshold = 0.85  # 显存使用超过85%时启用极简模式
        self.enable_memory_monitoring = True
        
        # ：初始化POI API和工具模块
        from chinatravel.environment.tools.poi.apis import Poi
        from chinatravel.environment.tools.transportation.apis import Transportation
        self.poi_api = Poi()
        self.transportation_api = Transportation()
        
        # 验证器和生成器（在analyze_constraints后初始化）
        self.poi_selector = None
        self.transport_generator = None
        

        self.constraint_analysis_prompt = """你是专业的旅行需求分析师。请深度分析用户的旅行需求，特别关注用户的真实意图和偏好。

用户需求：**{user_query}** 一切必须以遵循用户需求为根本
人数：{people_number}人
天数：{days}天
数据库匹配结果：{database_matching_result}

数据库匹配结果（这是区分【名称】和【类型】的唯一标准
关键规则：
1. 上面列出的名称 → 必须放入【名称】字段
2. 上面列出的类型 → 必须放入【类型】字段

**如何区分"名称"和"类型"？**
1. **查看是否有数据库匹配结果**：
   - 如果某个词被标记为"「XXX」是景点名称" → **必须**放入名称字段（required_attraction_names或forbidden_attraction_names）
   - 如果某个词杯标记为"「XXX」是景点类型" → **必须**放入类型字段（required_attraction_types或forbidden_attraction_types）
   - 如果某个词杯标记为"「XXX」是餐厅名称" → **必须**放入名称字段（required_restaurants或forbidden_restaurants）
   - 如果某个词杯标记为"「XXX」是餐厅类型" → **必须**放入类型字段（required_restaurant_types或forbidden_restaurant_types）
   - 如果某个词杯标记为"「XXX」是酒店名称" → **必须**放入名称字段（required_hotels或forbidden_hotels）
   - 如果某个词杯标记为"「XXX」是酒店类型" → **必须**放入类型字段（required_hotel_features或forbidden_hotel_features）

**极其重要的原则**：
1. **仅从用户需求中提取约束，绝对不要添加任何用户未提及的内容！**
2. **如果用户没有明确要求，对应字段必须为空数组[]！**
3. **严格区分"具体名称"和"类型/特征"！**
4. **⚠️⚠️关键中的关键：正确识别肯定词和否定词！**
   - **肯定词**（"**希望**"、"**要求**"、"**想要**"、"**必须**"、"**喜欢**"） → 使用`required_*`字段
   - **否定词**（"**不希望**"、"**不要**"、"**禁止**"、"**避免**"、"**不想**"、"**不喜欢**"） → 使用`forbidden_*`字段
   
   **特别注意：肯定词后面用"和"连接的所有项目都是required，不是forbidden！**
   
   **正确示例**：
   "希望游览A 和 B 和 C" → required: ["A", "B", "C"], forbidden: []
   "不希望游览A 和 B 和 C" → required: [], forbidden: ["A", "B", "C"]
   "希望游览A，不希望游览B" → required: ["A"], forbidden: ["B"]
   
   **错误示例**（必须避免）：
   "希望游览A 和 B 和 C" → required: ["C"], forbidden: ["A", "B"]（错！A和B也应该在required中）
   "希望游览A 和 B" → required: ["B"], forbidden: ["A"]（错！A和B都应该在required中）

**字段填充规则**：必须参考上方数据库，不能遗漏
### 景点约束（4个字段）
- `required_attraction_names`: **仅限**具体景点名称
- `forbidden_attraction_names`: **仅限**具体景点名称
- `required_attraction_types`: **用户要求的**景点类型**
- `forbidden_attraction_types`: **用户禁止的**景点类型**

#### 餐厅约束（4个字段）
- `required_restaurants`: 用户要求的**具体餐厅名称**
- `forbidden_restaurants`: 用户禁止的**具体餐厅名称**
- `required_restaurant_types`: 用户要求的**餐厅类型**
- `forbidden_restaurant_types`: 用户禁止的**餐厅类型**

#### 酒店约束（4个字段）
- `required_hotels`: 用户要求的**具体酒店名称**
- `forbidden_hotels`: 用户禁止的**具体酒店名称**
- `required_hotel_features`: 用户要求的**酒店特征**（如"免费停车"、"泳池"、"桑拿"、"单人床"、"双人床"）
- `forbidden_hotel_features`: 用户禁止的**酒店特征**（如"充电桩"、"停车场"）

**正确示例**（酒店特征）：
用户说"希望入住有免费停车的酒店" → required_hotel_features: ["免费停车"], forbidden_hotel_features: []
用户说"不希望入住有充电桩的酒店" → required_hotel_features: [], forbidden_hotel_features: ["充电桩"]
用户说"不希望入住以下类型的酒店充电桩" → required_hotel_features: [], forbidden_hotel_features: ["充电桩"]

**错误示例**（必须避免）：
"不希望入住有充电桩的酒店" → required_hotel_features: ["充电桩"]（错！应该在forbidden_hotel_features）

### 预算约束（极其重要，必须准确区分！）

#### 如何区分预算类型？

**⚠️⚠️核心规则（必须严格遵守）⚠️⚠️⚠️**：
1. **只有明确说"总预算"/"旅行预算"才是总预算！**
2. **"在XX上的预算"永远指XX这一项的预算，不是总预算！**
3. **绝对不要自己计算或推测预算分配！**

**关键判断规则**：
- 如果用户说"**总预算**"、"**旅行预算**"、"**整个旅行的预算**" → budget_constraints
- 如果用户说"**在XX上的预算**" → 对应的具体预算字段！**绝对不是**budget_constraints！

#### 总预算（只有这2种表述才是总预算！）
- "在旅行上的总预算为X元" → budget_constraints: [{{"type": "total", "total": X}}]
- "总预算X元" → budget_constraints: [{{"type": "total", "total": X}}]
- "旅行预算X元" → budget_constraints: [{{"type": "total", "total": X}}]

#### 餐厅预算（不是总预算！）
- "**在用餐上的预算为X元**" → restaurant_budget: {{"total": X}}, budget_constraints: []
- "**餐厅预算X元**" → restaurant_budget: {{"total": X}}, budget_constraints: []
- "每餐预算不超过X元" → restaurant_budget: {{"per_meal": X}}, budget_constraints: []

#### 住宿预算（⚠️⚠️极其重要，绝对不是总预算！）
- "**在住宿上的预算为X元**" → accommodation_budget: {{"total": X}}, budget_constraints: []
  - X就是住宿的总预算！不要除以任何数字！
  - budget_constraints必须为空数组[]！
- "**酒店预算X元**" → accommodation_budget: {{"total": X}}, budget_constraints: []
- "每晚不超过X元" → accommodation_budget: {{"per_night": X}}, budget_constraints: []

#### 交通预算（⚠️⚠️极其重要，绝对不是总预算！）
- "**在城市内出行的预算为X元**" → transport_budget: {{"innercity_total": X}}, budget_constraints: []
  - "城市内出行"指的是市内交通（地铁、出租车、公交），不是总预算！
  - budget_constraints必须为空数组[]！
- "**在交通上的预算为X元**" → transport_budget: {{"innercity_total": X}}, budget_constraints: []
- "**城际交通预算X元**" → transport_budget: {{"intercity_total": X}}, budget_constraints: []
- "**出租车预算X元**" → transport_budget: {{"taxi_total": X}}, budget_constraints: []

#### 景点预算（极其重要！）
- "**在游览上的预算为X元**" → attraction_budget: {{"total": X}}, budget_constraints: []
- "**景点预算X元**" → attraction_budget: {{"total": X}}, budget_constraints: []
- "**门票预算X元**" → attraction_budget: {{"total": X}}, budget_constraints: []
- "只游览免费景点" → free_attractions_only: true

**注意区分**：
- "在游览上的预算" = 景点门票预算（不是总预算！）
- "旅行总预算" = 所有费用的总和

### 🚗 交通约束（极其重要，必须准确区分市内和跨城市！）

#### 如何区分市内交通和跨城市交通？

**核心判断标准**：
1. 看关键词：
   - "**在城市内**出行"、"**市内**交通" → 市内交通
   - "**前往目的地**"、"**返回**"、"**去程**"、"**往返**" → 跨城市交通

2. 看交通工具：
   - **airplane/flight/飞机/航班** → 只能是跨城市交通（市内没有飞机！）
   - **train/火车/高铁** → 只能是跨城市交通（市内没有火车！）
   - **taxi/metro/walk** → 只能是市内交通

#### 市内交通（只有3种：taxi、metro、walk）

**市内交通预算**：
- "在城市内出行的预算为X元" → transport_budget: {{"innercity_total": X}}

**市内交通方式**：
- "不希望以taxi方式**在城市内**出行" → forbidden_innercity_transport_modes: ["taxi"]
- "希望以walk方式**在城市内**出行" → required_innercity_transport_modes: ["walk"]

#### 跨城市交通（只有2种：train、flight）

**跨城市交通预算**：
- "跨城市交通的预算为X元" → transport_budget: {{"intercity_total": X}}

**跨城市交通方式**（核心规则）：
1. **识别用户说的交通工具**：
   - airplane/flight/飞机 → 统一识别为 flight
   - train/火车/高铁 → 统一识别为 train

2. **识别方向**：
   - "前往"、"去"、"去程" → 去程（outbound）
   - "返回"、"回"、"返程" → 返程（inbound）
   - 两者都没提 → 去程+返程都适用

3. **识别意图**：
   - 肯定词("希望"、"想要") → 使用该方式
   - 否定词("不希望"、"不要") → 使用另一种方式（只有2选1！）

**正确示例**：
"不希望乘坐airplane前往" → outbound_transport_mode: "train", forbidden_innercity_transport_modes: []
"不希望乘坐train前往" → outbound_transport_mode: "flight", forbidden_innercity_transport_modes: []
"不希望乘坐airplane返回" → inbound_transport_mode: "train", forbidden_innercity_transport_modes: []
"不希望乘坐airplane前往目的地，不希望乘坐airplane返回" → outbound: "train", inbound: "train"
"希望乘坐train前往" → outbound_transport_mode: "train"
"不希望乘坐train" → outbound: "flight", inbound: "flight"

**错误示例**（必须避免）：
"不希望乘坐airplane前往" → forbidden_innercity_transport_modes: ["airplane"]（错！airplane不是市内交通）
"不希望乘坐airplane前往" → outbound_transport_mode: null（错！应该是"train"）

### 逻辑关系（重要！）

#### OR逻辑（"任意一个"、"或"）
如果用户说"**要求满足以下任意一个**"或"**X或Y**"：
- 只提取第一个最容易满足的约束
- 或者在attraction_logic中标注"OR"关系

**示例**：
- "希望游览天府芙蓉园 或 在用餐上的预算为600元"
  → 选择其一：required_attraction_names: ["天府芙蓉园"], restaurant_budget保持null
  → 或者：restaurant_budget: {{"total": 600}}, required_attraction_names保持[]
  
#### AND逻辑（"并且"、"和"）
如果用户说"**X 和 Y**"：
- 同时提取两个约束

---

## 输出JSON格式

**⚠️⚠️输出前必须检查的事项 ⚠️⚠️⚠️**：
关键提醒：
1. **预算区分**（极其重要）：
   - "总预算" → budget_constraints
   - "在XX上的预算" → 对应的XX_budget（不是总预算！）
2. 预算字段未提及时设为**null**（不要设为0）
3. 跨城市交通：否定词 → 使用另一种方式（不是null！）
4. OR逻辑：优先选择最容易满足的一个约束

```json
{{
    "hard_constraints": [],
    "required_attraction_names": [],
    "forbidden_attraction_names": [],
    "required_attraction_types": [],
    "forbidden_attraction_types": [],
    "required_restaurants": [],
    "forbidden_restaurants": [],
    "required_restaurant_types": [],
    "forbidden_restaurant_types": [],
    "required_hotels": [],
    "forbidden_hotels": [],
    "required_hotel_features": [],
    "forbidden_hotel_features": [],
    "accommodation_budget": {{"total": null, "per_night": null}},
    "restaurant_budget": {{"total": null, "per_meal": null}},
    "transport_budget": {{"innercity_total": null, "intercity_total": null, "taxi_total": null}},
    "attraction_budget": {{"total": null}},
    "free_attractions_only": false,
    "forbidden_innercity_transport_modes": [],
    "required_innercity_transport_modes": [],
    "outbound_transport_mode": null,
    "inbound_transport_mode": null,
    "attraction_logic": "",
    "preference_constraints": [],
    "time_constraints": [],
    "budget_constraints": [],
    "dining_preferences": [],
    "accommodation_preferences": []
}}
```

**预算识别对比示例**（极其重要，必须准确区分）：

**正确示例**：
"在旅行上的总预算为17600元" → budget_constraints: [{{"type": "total", "total": 17600}}], 其他预算字段为null
"在用餐上的预算为600元" → restaurant_budget: {{"total": 600}}, budget_constraints: []
"在住宿上的预算为5000元" → accommodation_budget: {{"total": 5000}}, budget_constraints: []
"在住宿上的预算为2700元" → accommodation_budget: {{"total": 2700}}, budget_constraints: []
"在游览上的预算为300元" → attraction_budget: {{"total": 300}}, budget_constraints: []
"景点门票预算500元" → attraction_budget: {{"total": 500}}, budget_constraints: []
"每晚住宿不超过500元" → accommodation_budget: {{"per_night": 500}}, budget_constraints: []

**错误示例**（必须避免）：
"在用餐上的预算为600元" → budget_constraints: [{{"type": "total", "total": 600}}]（错！这不是总预算！）
"在住宿上的预算为5000元" → budget_constraints: [{{"type": "total", "total": 5000}}]（错！这不是总预算！）
"在住宿上的预算为2700元" → budget_constraints: [{{"type": "total", "total": 2700}}]（错！这不是总预算！）
"在住宿上的预算为2700元" → accommodation_budget: {{"total": 900}}, budget_constraints: [{{"type": "total", "total": 2700}}]（错！2700是住宿预算，不要自己计算分配！）
"在游览上的预算为300元" → budget_constraints: [{{"type": "total", "total": 300}}]（错！这不是总预算！）

**字段说明**（仅供理解，不要输出到JSON中）：
- 景点：required_attraction_names（具体名称）、forbidden_attraction_names、required_attraction_types（景点类型）、forbidden_attraction_types
- 餐厅：required_restaurants（具体名称）、forbidden_restaurants、required_restaurant_types（餐厅类型）、forbidden_restaurant_types
- 酒店：required_hotels（具体名称）、forbidden_hotels、required_hotel_features（酒店特征）、forbidden_hotel_features
"""

    def _cleanup_memory(self):
        """清理内存和显存"""
        try:
            # Python垃圾回收
            gc.collect()
            
            # 清理GPU缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                print("   🧹 GPU显存清理完成")
            else:
                print("   🧹 内存清理完成（无GPU）")
                
        except Exception as e:
            print(f"   内存清理时出现警告: {e}")
    
    def _check_memory_usage(self) -> Dict[str, Any]:
        """检查内存和显存使用情况"""
        memory_info = {}
        
        try:
            # 系统内存监控
            process = psutil.Process()
            memory_info['system_memory_percent'] = psutil.virtual_memory().percent
            memory_info['process_memory_mb'] = process.memory_info().rss / 1024 / 1024
            
            # GPU显存监控
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    allocated = torch.cuda.memory_allocated(i) / 1024**3
                    reserved = torch.cuda.memory_reserved(i) / 1024**3
                    total = torch.cuda.get_device_properties(i).total_memory / 1024**3
                    
                    memory_info[f'gpu_{i}_allocated_gb'] = allocated
                    memory_info[f'gpu_{i}_reserved_gb'] = reserved
                    memory_info[f'gpu_{i}_total_gb'] = total
                    memory_info[f'gpu_{i}_percent'] = (allocated / total * 100) if total > 0 else 0
                    
                    print(f"   GPU {i} 显存: {allocated:.2f}GB / {total:.2f}GB ({memory_info[f'gpu_{i}_percent']:.1f}%)")
            
            print(f"   系统内存使用: {memory_info['system_memory_percent']:.1f}%")
            
        except Exception as e:
            print(f"   内存监控失败: {e}")
            
        return memory_info

    def run(self, query, prob_idx, oracle_translation=False, oralce_translation=False):
        """运行旅行规划"""
        self.reset_clock()
        
        # 🧹 关键改进：开始前清理显存
        print("\n🧹 清理前一次处理的显存占用...")
        self._cleanup_memory()
        
        # 显存监控（如果启用）
        if self.enable_memory_monitoring:
            print("\n当前内存状态:")
            self._check_memory_usage()

        try:
            # 解析查询
            print(f"\n正在解析查询: {query.get('nature_language', '')[:50]}...")
            parsed_query = self._parse_query(query)
            
            # 分析约束条件
            print("正在分析约束条件...")
            constraints = self._analyze_constraints(parsed_query)
            
            # 检索相关信息
            print("🔎 正在检索相关旅游信息...")
            context_info = self._retrieve_context(parsed_query, constraints)
            
            # 生成旅行计划
            print("正在生成旅行计划...")
            itinerary = self._generate_itinerary(parsed_query, constraints, context_info)
            
            # 新架构：大部分验证已在生成时完成，只需轻量验证
            print("正在进行轻量验证（生成阶段已确保质量）...")
            validated_itinerary = itinerary
            
            # 保留：确保城际交通的transports数组完整性（特殊逻辑）
            print("🚌 正在验证城际交通完整性...")
            validated_itinerary = self._ensure_transport_completeness(validated_itinerary, parsed_query["people_number"])
            
            # 保留：最终检查用户要求的景点是否被包含
            print("正在验证用户要求的景点...")
            validated_itinerary = self._validate_required_attractions(validated_itinerary, constraints)
            
            # 保留：基础的验证和优化（用于最终检查）
            print("正在进行最终检查...")
            validated_itinerary = self._validate_and_optimize(validated_itinerary, constraints)
            
            result = {
                "people_number": parsed_query["people_number"],
                "start_city": parsed_query["start_city"],
                "target_city": parsed_query["target_city"],
                "itinerary": validated_itinerary,
                "elapsed_time(sec)": time.time() - self.start_clock,
            }
            

            
            print(f"旅行计划生成完成！耗时: {result['elapsed_time(sec)']:.2f}秒")
            
            return True, result
            
        except Exception as e:
            print(f"旅行规划生成失败: {e}")
            result = {
                "itinerary": [], 
                "elapsed_time(sec)": time.time() - self.start_clock, 
                "error": str(e)
            }
            return False, result
    
    def _get_default_constraints(self) -> Dict[str, Any]:
        """获取默认约束（统一字段结构）"""
        return {
            "hard_constraints": [],
            "preference_constraints": [],
            "time_constraints": [],
            "budget_constraints": [],
            # 景点约束（4个字段）
            "required_attraction_names": [],
            "forbidden_attraction_names": [],
            "required_attraction_types": [],
            "forbidden_attraction_types": [],
            "attraction_preferences": [],
            "forbidden_attractions": [],
            # 餐厅约束（4个字段）
            "required_restaurants": [],
            "forbidden_restaurants": [],
            "required_restaurant_types": [],
            "forbidden_restaurant_types": [],
            # 酒店约束（4个字段）
            "required_hotels": [],
            "forbidden_hotels": [],
            "required_hotel_features": [],
            "forbidden_hotel_features": [],
            # 预算约束
            "accommodation_budget": {},
            "restaurant_budget": {},
            "transport_budget": {},
            "attraction_budget": {},
            "free_attractions_only": False,
            # 交通约束
            "forbidden_innercity_transport_modes": [],
            "required_innercity_transport_modes": [],
            "outbound_transport_mode": None,
            "inbound_transport_mode": None,
            # 其他
            "attraction_logic": "",
            "dining_preferences": [],
            "accommodation_preferences": []
        }
    
    def _parse_query(self, query: Dict[str, Any]) -> Dict[str, Any]:
        """解析查询"""
        return {
            "uid": query.get("uid", ""),
            "start_city": query.get("start_city", ""),
            "target_city": query.get("target_city", ""),
            "days": query.get("days", 3),
            "people_number": query.get("people_number", 2),
            "nature_language": query.get("nature_language", ""),
            "hard_logic_py": query.get("hard_logic_py", [])
        }
    
    def _load_city_database(self, city: str) -> Dict[str, Any]:
        """加载指定城市的景点、餐厅、酒店数据
        
        Args:
            city: 城市名称（如"上海"、"北京"）
        
        Returns:
            包含景点、餐厅、酒店数据的字典
        """
        import pandas as pd
        
        # 城市名称映射（中文 -> 英文拼音）
        city_name_map = {
            "北京": "beijing",
            "上海": "shanghai",
            "广州": "guangzhou",
            "深圳": "shenzhen",
            "成都": "chengdu",
            "杭州": "hangzhou",
            "重庆": "chongqing",
            "武汉": "wuhan",
            "苏州": "suzhou",
            "南京": "nanjing"
        }
        
        # 转换城市名称
        city_en = city_name_map.get(city, city.lower())
        
        database_path = os.path.join(project_root_path, "environment", "database")
        
        result = {
            "attractions": {},  # {name: type}
            "restaurants": {},  # {name: cuisine}
            "hotels": {},       # {name: features}
        }
        
        # 读取景点数据
        try:
            attraction_file = os.path.join(database_path, "attractions", city_en, "attractions.csv")
            if os.path.exists(attraction_file):
                df = pd.read_csv(attraction_file)
                for _, row in df.iterrows():
                    result["attractions"][row["name"]] = row["type"]
            else:
                print(f"      景点文件不存在: {attraction_file}")
        except Exception as e:
            print(f"      读取景点文件失败: {e}")
            import traceback
            traceback.print_exc()
        
        # 读取餐厅数据
        try:
            restaurant_file = os.path.join(database_path, "restaurants", city_en, f"restaurants_{city_en}.csv")
            if os.path.exists(restaurant_file):
                df = pd.read_csv(restaurant_file)
                for _, row in df.iterrows():
                    result["restaurants"][row["name"]] = row["cuisine"]
            else:
                print(f"      餐厅文件不存在: {restaurant_file}")
        except Exception as e:
            print(f"      读取餐厅文件失败: {e}")
            import traceback
            traceback.print_exc()
        
        # 读取酒店数据
        try:
            accommodation_file = os.path.join(database_path, "accommodations", city_en, "accommodations.csv")
            if os.path.exists(accommodation_file):
                df = pd.read_csv(accommodation_file)
                for _, row in df.iterrows():
                    result["hotels"][row["name"]] = row["featurehoteltype"]
            else:
                print(f"      酒店文件不存在: {accommodation_file}")
        except Exception as e:
            print(f"      读取酒店文件失败: {e}")
            import traceback
            traceback.print_exc()
        
        print(f"   📚 已加载{city}数据库: {len(result['attractions'])}个景点, {len(result['restaurants'])}个餐厅, {len(result['hotels'])}个酒店")
        
        return result
    
    def _match_user_input_with_database(self, user_query: str, city_database: Dict[str, Any]) -> str:
        """将数据库中的每个名称和类型逐个检查是否出现在用户输入中
        
        Args:
            user_query: 用户的自然语言需求
            city_database: 城市数据库（包含景点、餐厅、酒店）
        
        Returns:
            增强的提示信息，包含所有匹配到的名称及其类型
        """
        enhanced_info = []
        matched_positions = set()  # 记录已匹配的字符位置，避免子串重复匹配
        
        # 关键改进：按名称长度从长到短排序，优先匹配长名称（避免子串问题）
        print(f"      检查景点: 共{len(city_database['attractions'])}个")
        sorted_attractions = sorted(city_database["attractions"].items(), 
                                   key=lambda x: len(x[0]), 
                                   reverse=True)  # 按名称长度降序
        
        for attraction_name, attraction_type in sorted_attractions:
            if attraction_name in user_query:
                # 检查这个名称的位置是否已经被更长的名称占用
                start_idx = user_query.find(attraction_name)
                while start_idx != -1:
                    end_idx = start_idx + len(attraction_name)
                    # 检查这个范围是否与已匹配的范围重叠
                    if not any(start_idx <= pos < end_idx or start_idx < pos <= end_idx 
                              for pos in matched_positions):
                        # 标记这个范围为已匹配
                        matched_positions.update(range(start_idx, end_idx))
                        enhanced_info.append(f"「{attraction_name}」是景点名称")
                        print(f"         发现景点: {attraction_name} ")
                        break  # 找到一个就够了
                    # 查找下一个出现位置
                    start_idx = user_query.find(attraction_name, end_idx)
        
        # ：收集所有景点类型并检查是否在用户输入中
        attraction_types = set(city_database["attractions"].values())
        matched_attraction_types = []
        for attr_type in attraction_types:
            if attr_type and attr_type in user_query:
                matched_attraction_types.append(attr_type)
                enhanced_info.append(f"「{attr_type}」是景点类型")
                print(f"         发现景点类型: {attr_type}")
        
        # 关键改进2：遍历数据库中的每个餐厅名称，按长度排序避免子串匹配
        print(f"      检查餐厅: 共{len(city_database['restaurants'])}个")
        sorted_restaurants = sorted(city_database["restaurants"].items(), 
                                   key=lambda x: len(x[0]), 
                                   reverse=True)  # 按名称长度降序
        
        for restaurant_name, cuisine in sorted_restaurants:
            if restaurant_name in user_query:
                # 检查这个名称的位置是否已经被更长的名称占用
                start_idx = user_query.find(restaurant_name)
                while start_idx != -1:
                    end_idx = start_idx + len(restaurant_name)
                    # 检查这个范围是否与已匹配的范围重叠
                    if not any(start_idx <= pos < end_idx or start_idx < pos <= end_idx 
                              for pos in matched_positions):
                        # 标记这个范围为已匹配
                        matched_positions.update(range(start_idx, end_idx))
                        enhanced_info.append(f"「{restaurant_name}」是餐厅名称")
                        print(f"         发现餐厅: {restaurant_name} ")
                        break
                    start_idx = user_query.find(restaurant_name, end_idx)
        
        # ：收集所有餐厅菜系类型并检查是否在用户输入中
        restaurant_cuisines = set(city_database["restaurants"].values())
        matched_restaurant_types = []
        for cuisine in restaurant_cuisines:
            if cuisine and cuisine in user_query:
                matched_restaurant_types.append(cuisine)
                enhanced_info.append(f"「{cuisine}」是餐厅菜系类型")
                print(f"         发现餐厅菜系类型: {cuisine}")
        
        # 关键改进3：遍历数据库中的每个酒店名称，按长度排序避免子串匹配
        print(f"      检查酒店: 共{len(city_database['hotels'])}个")
        sorted_hotels = sorted(city_database["hotels"].items(), 
                              key=lambda x: len(x[0]), 
                              reverse=True)  # 按名称长度降序
        
        for hotel_name, features in sorted_hotels:
            if hotel_name in user_query:
                # 检查这个名称的位置是否已经被更长的名称占用
                start_idx = user_query.find(hotel_name)
                while start_idx != -1:
                    end_idx = start_idx + len(hotel_name)
                    # 检查这个范围是否与已匹配的范围重叠
                    if not any(start_idx <= pos < end_idx or start_idx < pos <= end_idx 
                              for pos in matched_positions):
                        # 标记这个范围为已匹配
                        matched_positions.update(range(start_idx, end_idx))
                        enhanced_info.append(f"「{hotel_name}」是酒店名称")
                        print(f"         发现酒店名称: {hotel_name} (特征: {features})")
                        break
                    start_idx = user_query.find(hotel_name, end_idx)
        
        # ：收集所有酒店特征并检查是否在用户输入中
        # 酒店特征可能是多个特征组合，需要分割
        hotel_features_set = set()
        for features_str in city_database["hotels"].values():
            if features_str and isinstance(features_str, str):
                # 分割特征（假设用逗号或分号分隔）
                for feature in features_str.replace('，', ',').replace('；', ';').replace(';', ',').split(','):
                    feature = feature.strip()
                    if feature:
                        hotel_features_set.add(feature)
        
        matched_hotel_features = []
        for feature in hotel_features_set:
            if feature and feature in user_query:
                matched_hotel_features.append(feature)
                enhanced_info.append(f"「{feature}」是酒店特征")
                print(f"         发现酒店特征: {feature}")

        #数据库匹配结果放到一个变量里：
        database_match_result = "\n".join(f"   {info}" for info in enhanced_info)

        return database_match_result
        
    
    def _analyze_constraints(self, parsed_query: Dict[str, Any]) -> Dict[str, Any]:
        """分析约束条件"""
        try:
            # 注意：hard_logic_py只在开发测试时可用，正式评测时不会提供
            # 我们需要完全依靠nature_language来理解用户约束
            
            # 关键改进1：先加载目标城市和出发城市的数据库
            print("   📚 正在加载城市数据库...")
            target_city = parsed_query.get("target_city", "")
            start_city = parsed_query.get("start_city", "")
            
            city_database = {}
            if target_city:
                city_database = self._load_city_database(target_city)
            
            # 如果开始城市不同，也加载（用于匹配可能的餐厅/酒店名称）
            if start_city and start_city != target_city:
                start_city_db = self._load_city_database(start_city)
                # 合并数据库
                city_database["attractions"].update(start_city_db["attractions"])
                city_database["restaurants"].update(start_city_db["restaurants"])
                city_database["hotels"].update(start_city_db["hotels"])
            
            # 关键改进2：将用户输入与数据库进行匹配
            enhanced_info = self._match_user_input_with_database(
                parsed_query["nature_language"], 
                city_database
            )
            
            # 关键改进3：在提示词中加入匹配信息
            user_query_with_context = parsed_query["nature_language"]
            if enhanced_info:
                user_query_with_context += "\n" + enhanced_info
                print("   已匹配用户输入与数据库:")
                print(enhanced_info)
            
            # 关键改进：优先使用LLM进行深度约束分析
            print("   🧠 使用LLM进行深度约束分析...")
            messages = [
                {"role": "system", "content": "你是专业的旅行需求分析师，擅长理解用户的真实意图和偏好。不需要解释说明"},
                {"role": "user", "content": self.constraint_analysis_prompt.format(
                    user_query=user_query_with_context,
                    people_number=parsed_query["people_number"],
                    days=parsed_query["days"],
                    database_matching_result=enhanced_info
                )}
            ]
            
            try:
                response = self.backbone_llm(messages, one_line=False, json_mode=True)

                
                # 🧹 关键改进：LLM调用完成后立即清理显存
                print("   🧹 清理约束分析LLM使用的显存...")
                self._cleanup_memory()
                
                cleaned_response = self._clean_json_response(response)
                llm_constraints = json.loads(cleaned_response)
                
                # 使用LLM分析结果作为主要约束（统一字段结构）
                constraints = {
                    "hard_constraints": llm_constraints.get("hard_constraints", []),
                    "preference_constraints": llm_constraints.get("preference_constraints", []),
                    "time_constraints": llm_constraints.get("time_constraints", []),
                    "budget_constraints": llm_constraints.get("budget_constraints", []),
                    
                    # 景点约束（4个字段：名称+类型）
                    "required_attraction_names": llm_constraints.get("required_attraction_names", []),
                    "forbidden_attraction_names": llm_constraints.get("forbidden_attraction_names", []),
                    "required_attraction_types": llm_constraints.get("required_attraction_types", []),
                    "forbidden_attraction_types": llm_constraints.get("forbidden_attraction_types", []),
                    # 兼容旧字段名
                    "attraction_preferences": llm_constraints.get("required_attraction_names", []) + llm_constraints.get("required_attraction_types", []),
                    "forbidden_attractions": llm_constraints.get("forbidden_attraction_names", []) + llm_constraints.get("forbidden_attraction_types", []),
                    
                    # 🍽️ 餐厅约束（4个字段）
                    "required_restaurants": llm_constraints.get("required_restaurants", []),
                    "forbidden_restaurants": llm_constraints.get("forbidden_restaurants", []),
                    "required_restaurant_types": llm_constraints.get("required_restaurant_types", []),
                    "forbidden_restaurant_types": llm_constraints.get("forbidden_restaurant_types", []),
                    
                    # 酒店约束（4个字段）
                    "required_hotels": llm_constraints.get("required_hotels", []),
                    "forbidden_hotels": llm_constraints.get("forbidden_hotels", []),
                    "required_hotel_features": llm_constraints.get("required_hotel_features", []),
                    "forbidden_hotel_features": llm_constraints.get("forbidden_hotel_features", []),
                    
                    # 预算约束
                    "accommodation_budget": llm_constraints.get("accommodation_budget", {}),
                    "restaurant_budget": llm_constraints.get("restaurant_budget", {}),
                    "transport_budget": llm_constraints.get("transport_budget", {}),
                    "attraction_budget": llm_constraints.get("attraction_budget", {}),
                    "free_attractions_only": llm_constraints.get("free_attractions_only", False),
                    
                    # 🚗 交通约束
                    "forbidden_innercity_transport_modes": llm_constraints.get("forbidden_innercity_transport_modes", []),
                    "required_innercity_transport_modes": llm_constraints.get("required_innercity_transport_modes", []),
                    "outbound_transport_mode": llm_constraints.get("outbound_transport_mode", None),
                    "inbound_transport_mode": llm_constraints.get("inbound_transport_mode", None),
                    
                    # 其他
                    "attraction_logic": llm_constraints.get("attraction_logic", ""),
                    "dining_preferences": llm_constraints.get("dining_preferences", []),
                    "accommodation_preferences": llm_constraints.get("accommodation_preferences", [])
                }
                
                print(f"   LLM分析完成:")
                print(f"      必须景点名称: {constraints['required_attraction_names']}")
                print(f"      必须景点类型: {constraints['required_attraction_types']}")
                print(f"      🚫 禁止景点名称: {constraints['forbidden_attraction_names']}")
                print(f"      🚫 禁止景点类型: {constraints['forbidden_attraction_types']}")
                print(f"      🍽️ 必须餐厅: {constraints['required_restaurants']}")
                print(f"      🚫 禁止餐厅: {constraints['forbidden_restaurants']}")
                print(f"      🥘 必须餐厅类型: {constraints['required_restaurant_types']}")
                print(f"      🚫 禁止餐厅类型: {constraints['forbidden_restaurant_types']}")
                print(f"      必须酒店: {constraints['required_hotels']}")
                print(f"      🚫 禁止酒店: {constraints['forbidden_hotels']}")
                print(f"      🏷️ 必须酒店特征: {constraints['required_hotel_features']}")
                print(f"      🚫 禁止酒店特征: {constraints['forbidden_hotel_features']}")
                if constraints['accommodation_budget']:
                    print(f"      住宿预算: {constraints['accommodation_budget']}")
                if constraints['restaurant_budget']:
                    print(f"      餐厅预算: {constraints['restaurant_budget']}")
                if constraints.get('transport_budget'):
                    print(f"      🚕 交通预算: {constraints['transport_budget']}")
                if constraints.get('attraction_budget'):
                    print(f"      🎫 景点预算: {constraints['attraction_budget']}")
                if constraints.get('forbidden_innercity_transport_modes'):
                    print(f"      🚫 禁止市内交通方式: {constraints['forbidden_innercity_transport_modes']}")
                if constraints.get('required_innercity_transport_modes'):
                    print(f"      要求市内交通方式: {constraints['required_innercity_transport_modes']}")
                if constraints.get('outbound_transport_mode'):
                    print(f"      去程交通方式: {constraints['outbound_transport_mode']}")
                if constraints.get('inbound_transport_mode'):
                    print(f"      返程交通方式: {constraints['inbound_transport_mode']}")
                if constraints['free_attractions_only']:
                    print(f"      只游览免费景点: {constraints['free_attractions_only']}")
                if constraints['attraction_logic']:
                    print(f"      🧠 景点逻辑: {constraints['attraction_logic']}")
                print(f"      硬约束: {len(constraints['hard_constraints'])}个")
                
                # 关键修复：保存约束到实例属性
                self.constraints = constraints
                
                # ：如果有总预算但未分配，自动分配到各子项
                self._allocate_total_budget_if_needed(constraints, parsed_query)
                
            except json.JSONDecodeError as e:
                print(f"   LLM约束分析JSON解析失败: {e}")
                # 使用基础约束
                constraints = self._get_default_constraints()
                # 保存约束到实例属性
                self.constraints = constraints
                
                # ：如果有总预算但未分配，自动分配到各子项
                self._allocate_total_budget_if_needed(constraints, parsed_query)
                
            except Exception as e:
                print(f"   LLM约束分析失败: {e}")
                # 使用基础约束
                constraints = self._get_default_constraints()
            # 保存约束到实例属性
            self.constraints = constraints
            
            # ：如果有总预算但未分配，自动分配到各子项
            self._allocate_total_budget_if_needed(constraints, parsed_query)
            
            # ：先初始化交通生成器，再初始化POI选择器（POI选择器需要交通生成器来检查可达性）
            self.transport_generator = StrictTransportGenerator(self.transportation_api, self.poi_api, constraints)
            self.poi_selector = StrictPOISelector(self.rag_retriever, self.poi_api, constraints, 
                                                  prepared_data=None, transport_generator=self.transport_generator)
            
            return constraints
            
        except Exception as e:
            print(f"   约束分析失败: {e}")
            # 如果解析失败，返回默认约束
            constraints = self._get_default_constraints()
            # 保存约束到实例属性
            self.constraints = constraints
            
            # ：如果有总预算但未分配，自动分配到各子项
            self._allocate_total_budget_if_needed(constraints, parsed_query)
            
            # ：先初始化交通生成器，再初始化POI选择器（POI选择器需要交通生成器来检查可达性）
            self.transport_generator = StrictTransportGenerator(self.transportation_api, self.poi_api, constraints)
            self.poi_selector = StrictPOISelector(self.rag_retriever, self.poi_api, constraints, 
                                                  prepared_data=None, transport_generator=self.transport_generator)
            
            return constraints
    
    def _allocate_total_budget_if_needed(self, constraints: Dict[str, Any], parsed_query: Dict[str, Any]) -> None:
        """：如果有总预算但未分配到子项，自动进行合理分配"""
        try:
            budget_constraints = constraints.get("budget_constraints", [])
            
            # 检查是否有总预算约束
            total_budget = None
            for bc in budget_constraints:
                if isinstance(bc, dict) and bc.get("type") == "total":
                    total_budget = bc.get("total")
                    break
            
            if not total_budget:
                return  # 没有总预算，无需分配
            
            # 检查是否已经分配了子项预算
            has_accommodation_budget = constraints.get("accommodation_budget", {}).get("total") or constraints.get("accommodation_budget", {}).get("per_night")
            has_restaurant_budget = constraints.get("restaurant_budget", {}).get("total") or constraints.get("restaurant_budget", {}).get("per_meal")
            has_transport_budget = constraints.get("transport_budget", {}).get("innercity_total") or constraints.get("transport_budget", {}).get("intercity_total")
            
            if has_accommodation_budget and has_restaurant_budget and has_transport_budget:
                print(f"   预算已分配到子项，无需自动分配")
                return
            
            # 关键修复：自动分配总预算到各子项
            print(f"   检测到总预算 {total_budget}元，但未分配到子项，开始自动分配...")
            
            days = parsed_query.get("days", 3)
            people_num = parsed_query.get("people_number", 2)
            
            # 关键修复：动态查询实际交通价格，自适应调整预算分配
            start_city = parsed_query.get("start_city", "")
            target_city = parsed_query.get("target_city", "")
            
            # 查询实际最便宜的往返交通价格
            min_intercity_cost = self._estimate_minimum_intercity_cost(start_city, target_city, people_num)
            
            # 根据实际交通费用占比动态调整预算分配
            if min_intercity_cost > 0:
                # 计算交通费用占总预算的比例
                actual_transport_ratio = min_intercity_cost / total_budget
                
                # 关键修复：如果最低交通费用就超过总预算，直接报错
                if min_intercity_cost >= total_budget:
                    print(f"      预算不足：最低交通费用{min_intercity_cost:.0f}元 ≥ 总预算{total_budget:.0f}元")
                    print(f"      💡 建议：增加预算至少{min_intercity_cost * 1.5:.0f}元以上，或选择更近的目的地")
                    raise ValueError(f"总预算{total_budget:.0f}元不足以覆盖最低交通费用{min_intercity_cost:.0f}元，无法生成行程")
                
                # ：检查剩余预算是否足够基本生活费用（多日游需要住宿）
                remaining_budget = total_budget - min_intercity_cost
                if days > 1:
                    # 多日游：需要住宿 + 餐饮 + 市内交通
                    # 保守估算：最低50元/晚住宿 + 15元/餐 + 10元/天市内交通
                    min_accommodation = (days - 1) * 50  # 每晚至少50元
                    min_meals = days * 2 * 15  # 每天2餐，每餐至少15元
                    min_innercity = days * 10  # 每天至少10元市内交通
                    min_required = min_accommodation + min_meals + min_innercity
                    
                    if remaining_budget < min_required:
                        print(f"      预算严重不足：")
                        print(f"         - 最低交通费用: {min_intercity_cost:.0f}元")
                        print(f"         - 剩余预算: {remaining_budget:.0f}元")
                        print(f"         - 最低生活费用: {min_required:.0f}元")
                        print(f"           (住宿{min_accommodation}元 + 餐饮{min_meals}元 + 市内交通{min_innercity}元)")
                        print(f"      💡 建议：增加预算至少{min_intercity_cost + min_required:.0f}元以上")
                        raise ValueError(
                            f"总预算{total_budget:.0f}元不足：扣除交通{min_intercity_cost:.0f}元后，"
                            f"剩余{remaining_budget:.0f}元无法满足{days}天基本生活费用（需至少{min_required:.0f}元）"
                        )
                
                # 关键修复：如果实际最低费用超过按比例分配的预算，直接使用实际费用
                if actual_transport_ratio > 0.40:
                    # 交通费用很高（>40%），压缩其他项
                    intercity_ratio = 0.45
                    accommodation_ratio = 0.30
                    restaurant_ratio = 0.12
                    attraction_ratio = 0.08
                    innercity_ratio = 0.05
                    
                    # 检查45%是否足够覆盖实际最低费用
                    allocated_intercity = total_budget * intercity_ratio
                    if allocated_intercity < min_intercity_cost:
                        # 动态调整：确保城际预算至少能覆盖最低费用 + 10%缓冲
                        intercity_ratio = (min_intercity_cost * 1.1) / total_budget
                        # 重新分配剩余预算
                        remaining_ratio = 1.0 - intercity_ratio
                        accommodation_ratio = remaining_ratio * 0.50  # 剩余的50%给住宿
                        restaurant_ratio = remaining_ratio * 0.25     # 剩余的25%给餐饮
                        attraction_ratio = remaining_ratio * 0.15     # 剩余的15%给景点
                        innercity_ratio = remaining_ratio * 0.10      # 剩余的10%给市内交通
                        print(f"      预算极度紧张：最低交通{min_intercity_cost:.0f}元占比{actual_transport_ratio:.1%}")
                        print(f"      动态调整分配：城际{intercity_ratio:.1%}，住宿{accommodation_ratio:.1%}，餐饮{restaurant_ratio:.1%}")
                    else:
                        print(f"      交通费用占比{actual_transport_ratio:.1%}较高，调整分配：城际45%，住宿30%，餐饮12%")
                elif actual_transport_ratio > 0.30:
                    # 交通费用较高（30-40%），适度调整
                    intercity_ratio = 0.35
                    accommodation_ratio = 0.35
                    restaurant_ratio = 0.15
                    attraction_ratio = 0.10
                    innercity_ratio = 0.05
                    print(f"      交通费用占比{actual_transport_ratio:.1%}偏高，调整分配：城际35%，住宿35%，餐饮15%")
                else:
                    # 交通费用正常（<30%），使用标准分配
                    intercity_ratio = 0.25
                    accommodation_ratio = 0.40
                    restaurant_ratio = 0.20
                    attraction_ratio = 0.10
                    innercity_ratio = 0.05
                    print(f"      交通费用占比{actual_transport_ratio:.1%}正常，使用标准分配：城际25%，住宿40%，餐饮20%")
                
                # 关键修复：即使在"正常"范围内，也要确保分配的预算足够覆盖最低交通费用
                allocated_intercity = total_budget * intercity_ratio
                if allocated_intercity < min_intercity_cost:
                    print(f"      标准分配不足：{allocated_intercity:.0f}元 < 最低费用{min_intercity_cost:.0f}元")
                    # 动态调整：确保城际预算至少能覆盖最低费用 + 5%缓冲
                    intercity_ratio = (min_intercity_cost * 1.05) / total_budget
                    # 重新分配剩余预算
                    remaining_ratio = 1.0 - intercity_ratio
                    accommodation_ratio = remaining_ratio * 0.50  # 剩余的50%给住宿
                    restaurant_ratio = remaining_ratio * 0.25     # 剩余的25%给餐饮
                    attraction_ratio = remaining_ratio * 0.15     # 剩余的15%给景点
                    innercity_ratio = remaining_ratio * 0.10      # 剩余的10%给市内交通
                    print(f"      调整分配确保覆盖最低费用：城际{intercity_ratio:.1%}({total_budget * intercity_ratio:.0f}元)，住宿{accommodation_ratio:.1%}，餐饮{restaurant_ratio:.1%}")
            else:
                # 无法获取实际价格，使用保守分配（偏向交通）
                intercity_ratio = 0.30
                accommodation_ratio = 0.38
                restaurant_ratio = 0.17
                attraction_ratio = 0.10
                innercity_ratio = 0.05
                print(f"      无法获取实际交通价格，使用保守分配：城际30%，住宿38%，餐饮17%")
            
            intercity_budget = total_budget * intercity_ratio
            accommodation_budget_total = total_budget * accommodation_ratio
            restaurant_budget_total = total_budget * restaurant_ratio
            innercity_budget = total_budget * innercity_ratio
            
            # 计算每晚住宿预算（days-1晚）
            per_night_budget = accommodation_budget_total / max(1, days - 1) if days > 1 else accommodation_budget_total
            
            # 计算每餐预算（估算：3天约5-6餐）
            estimated_meals = (days - 1) * 2 + 1  # 第1天可能1餐，中间天2餐，最后1天1餐
            per_meal_budget = restaurant_budget_total / max(1, estimated_meals)
            
            # 更新约束
            if not has_accommodation_budget:
                constraints["accommodation_budget"] = {
                    "total": accommodation_budget_total,
                    "per_night": per_night_budget
                }
                print(f"      住宿预算: 总计{accommodation_budget_total:.0f}元, 每晚{per_night_budget:.0f}元")
            
            if not has_restaurant_budget:
                constraints["restaurant_budget"] = {
                    "total": restaurant_budget_total,
                    "per_meal": per_meal_budget
                }
                print(f"      🍽️ 餐饮预算: 总计{restaurant_budget_total:.0f}元, 每餐{per_meal_budget:.0f}元")
            
            if not has_transport_budget:
                constraints["transport_budget"] = {
                    "innercity_total": innercity_budget,
                    "intercity_total": intercity_budget,
                    "taxi_total": innercity_budget * 0.8  # 出租车占市内交通80%
                }
                print(f"      🚕 交通预算: 市内{innercity_budget:.0f}元, 城际{intercity_budget:.0f}元")
            
            print(f"   预算自动分配完成")
            
        except Exception as e:
            print(f"   预算自动分配失败: {e}")
            import traceback
            traceback.print_exc()
    
    def _calculate_max_distance_from_budget(self, constraints: Dict[str, Any], days: int, people_number: int = 2) -> Optional[float]:
        """优化：根据市内交通预算计算每天的最大移动距离，同时考虑必须景点需求
        
        策略：
        1. 获取市内交通总预算
        2. 估算每天的交通次数（5-8次）
        3. 关键：计算单人单次移动的预算（总预算÷人数÷次数）
        4. 根据地铁定价规则反推最大距离
        5. 🆕 检查必须景点距离，如果超出预算，给出优化建议
        
        Args:
            constraints: 约束条件
            days: 旅行天数
            people_number: 人数（重要！地铁费用=单价×人数）
        
        Returns:
            最大移动距离(km)，如果没有预算约束则返回None
        """
        try:
            transport_budget = constraints.get("transport_budget", {})
            if not transport_budget:
                return None
            
            innercity_total = transport_budget.get("innercity_total")
            if not innercity_total or innercity_total <= 0:
                return None
            
            print(f"      分析市内交通预算: {innercity_total}元, {days}天, {people_number}人")
            
            # 1. 计算每天平均预算（最后一天可能只有半天，实际活动天数约为days-0.5）
            effective_days = max(1, days - 0.5)  # 第1天晚到，最后1天早走
            daily_budget = innercity_total / effective_days
            print(f"         📅 有效活动天数: {effective_days:.1f}天, 每天预算: {daily_budget:.1f}元")
            
            # 2. 估算每天的交通次数
            # 完整一天：酒店→景点(1)→餐厅(2)→景点(3)→餐厅(4)→酒店(5) = 5次
            # 考虑弹性，估算5-7次
            estimated_trips_per_day = 6
            
            # 关键修复：地铁费用 = 单价 × 人数，所以要除以人数得到单人单次预算
            # 这样才能根据地铁定价表（单人单价）反推距离
            avg_budget_per_person_per_trip = daily_budget / estimated_trips_per_day / people_number
            print(f"         🚇 估算每天{estimated_trips_per_day}次交通 × {people_number}人")
            print(f"         单人单次预算: {avg_budget_per_person_per_trip:.1f}元")
            
            # 3. 根据地铁定价规则（单人单价）反推最大距离
            # 地铁定价：≤4km:2元, 4-9km:3元, 9-14km:4元, 14-21km:5元, 21-28km:6元...
            # 关键修复：预留往返火车站的预算（约8-10元）
            # 如果单次预算<1.5元，说明总预算不足以支持地铁，只能步行
            if avg_budget_per_person_per_trip < 1.5:
                # 预算极度紧张：只能步行 → 最多2km
                max_distance = 2.0
                print(f"         💡 预算极度紧张，基础限制: {max_distance}km (只能步行)")
                print(f"         🚶 建议：选择距离当前位置2km内的景点和餐厅，尽量步行")
                # 添加步行约束到constraints
                constraints["force_walk_mode"] = True  # 强制步行模式
            elif avg_budget_per_person_per_trip <= 2.5:
                # 预算紧张：主要2元地铁 → 最多4km
                max_distance = 4.0
                print(f"         💡 预算紧张，基础限制: {max_distance}km (主要使用2元地铁)")
            elif avg_budget_per_person_per_trip <= 3.5:
                # 适中预算：2-3元地铁 → 最多9km
                max_distance = 9.0
                print(f"         💡 适中预算，基础限制: {max_distance}km (主要使用2-3元地铁)")
            elif avg_budget_per_person_per_trip <= 4.5:
                # 较好预算：3-4元地铁 → 最多14km
                max_distance = 14.0
                print(f"         💡 较好预算，基础限制: {max_distance}km (主要使用3-4元地铁)")
            elif avg_budget_per_person_per_trip <= 6.5:
                # 充足预算：4-6元地铁 → 最多28km
                max_distance = 28.0
                print(f"         💡 充足预算，基础限制: {max_distance}km (可使用4-6元地铁)")
            elif avg_budget_per_person_per_trip <= 15:
                # 宽裕预算：可以偶尔使用短途出租车 → 最多40km
                # 注意：出租车是按车计费，1-4人共用1辆车，所以单人预算15元相当于可以用15×people_number的出租车
                max_distance = 40.0
                print(f"         💡 宽裕预算，基础限制: {max_distance}km (可使用出租车)")
            else:
                # 无限制：可以长距离出租车
                max_distance = None
                print(f"         💡 预算充足，不限制距离")
            
            # 🆕 4. 预算优化建议：如果交通预算紧张，检查是否可以从其他预算调配
            if max_distance and max_distance <= 4.0:
                print(f"\n      💡 预算优化建议：")
                print(f"         当前市内交通预算过低（{innercity_total}元），限制了行程灵活性")
                
                # 检查住宿预算
                accommodation_budget = constraints.get("accommodation_budget", {})
                if not accommodation_budget or (not accommodation_budget.get("total") and not accommodation_budget.get("per_night")):
                    print(f"         检测到住宿预算未设置，可能选择了高价酒店")
                    print(f"         建议方案1：设置住宿预算上限（如300元/晚），节省费用用于交通")
                
                # 计算建议的最低交通预算
                min_recommended_budget = 3.5 * people_number * estimated_trips_per_day * effective_days
                if innercity_total < min_recommended_budget:
                    print(f"         建议方案2：将市内交通预算提升至{min_recommended_budget:.0f}元以上")
                    print(f"            （支持平均9km的移动距离，更灵活安排行程）")
                
                print(f"         建议方案3：优化总预算分配比例，增加交通预算占比")
                print(f"            （推荐：住宿35%，餐饮20%，市内交通15%，城际交通25%）")
            
            return max_distance
            
        except Exception as e:
            print(f"      预算距离计算失败: {e}")
            return None
    
    def _estimate_minimum_intercity_cost(self, start_city: str, target_city: str, people_num: int) -> float:
        """：估算最便宜的往返城际交通费用（用于动态预算分配）"""
        try:
            # 查询去程和返程的交通数据
            outbound_data = self.rag_retriever.load_transport_direct(start_city, target_city)
            return_data = self.rag_retriever.load_transport_direct(target_city, start_city)
            
            min_outbound = float('inf')
            min_return = float('inf')
            
            # 找最便宜的去程
            for train in outbound_data.get('trains', []):
                cost = train.get('Cost')
                if cost is not None and cost < min_outbound:
                    min_outbound = cost
            
            for flight in outbound_data.get('flights', []):
                cost = flight.get('Cost')
                if cost is not None and cost < min_outbound:
                    min_outbound = cost
            
            # 找最便宜的返程
            for train in return_data.get('trains', []):
                cost = train.get('Cost')
                if cost is not None and cost < min_return:
                    min_return = cost
            
            for flight in return_data.get('flights', []):
                cost = flight.get('Cost')
                if cost is not None and cost < min_return:
                    min_return = cost
            
            # 计算往返总费用
            if min_outbound != float('inf') and min_return != float('inf'):
                total_cost = (min_outbound + min_return) * people_num
                print(f"      查询到最便宜往返交通: 去程{min_outbound}元 + 返程{min_return}元 × {people_num}人 = {total_cost}元")
                return total_cost
            else:
                print(f"      无法查询到有效的交通价格")
                return 0
                
        except Exception as e:
            print(f"      查询交通价格失败: {e}")
            return 0
    
    def _retrieve_context(self, parsed_query: Dict[str, Any], constraints: Dict[str, Any]) -> str:
        """检索相关上下文信息 - 优化版本，减少数据量"""
        context_parts = []
        
        try:
            # 构建搜索查询
            search_query = parsed_query["nature_language"]
            target_city = parsed_query["target_city"]
            start_city = parsed_query["start_city"]
            
            # 大幅增加景点数据，确保足够的不重复景点选择
            attractions = self.rag_retriever.search_attractions(search_query, target_city, top_k=200)  # 从100增加到200
            if attractions:
                context_parts.append("=== 可用景点数据 ===")
                for i, attr in enumerate(attractions[:100]):  # 从35增加到60个景点选项
                    context_parts.append(f"{i+1}. {attr['name']} | {attr['type']} | {attr['price']}元 | {attr['opentime']}-{attr['endtime']}")
            
            # 大幅增加餐厅数据，确保严格时间过滤后仍有足够选择
            restaurants = self.rag_retriever.search_restaurants(search_query, target_city, top_k=150)  # 进一步增加到150
            if restaurants:
                context_parts.append("=== 可用餐厅数据 ===")
                for i, rest in enumerate(restaurants[:50]):  # 从18增加到30个餐厅选项
                    context_parts.append(f"{i+1}. {rest['name']} | {rest['cuisine']} | {rest['price']}元 | {rest['opentime']}-{rest['endtime']}")
            
            # 提供完整的住宿数据
            accommodations = self.rag_retriever.search_accommodations("酒店住宿", target_city, top_k=6)
            if accommodations:
                context_parts.append("=== 可用住宿数据 ===")
                for i, acc in enumerate(accommodations[:4]):  # 恢复到4个
                    context_parts.append(f"{i+1}. {acc['name']} | {acc['price']}元/晚 | {acc['numbed']}床 | 房型:{1 if acc['numbed']==1 else 2}")
            
            # 提供完整的往返交通数据
            print(f"   加载去程交通: {start_city} -> {target_city}")
            outbound_transport = self.rag_retriever.load_transport_direct(start_city, target_city)
            
            print(f"   加载返程交通: {target_city} -> {start_city}")
            return_transport = self.rag_retriever.load_transport_direct(target_city, start_city)
            
            context_parts.append("=== 城际交通数据 ===")
            
            # 去程交通
            if outbound_transport['trains'] or outbound_transport['flights']:
                context_parts.append(f"【去程 {start_city}→{target_city}】")
                
                if outbound_transport['trains']:
                    context_parts.append("火车选项:")
                    for i, train in enumerate(outbound_transport['trains'][:5]):
                        context_parts.append(f"  {i+1}. TrainID:{train['TrainID']} | {train['From']}→{train['To']} | {train['BeginTime']}-{train['EndTime']} | {train['Cost']}元")
                
                if outbound_transport['flights']:
                    context_parts.append("航班选项:")
                    for i, flight in enumerate(outbound_transport['flights'][:3]):
                        context_parts.append(f"  {i+1}. FlightID:{flight['FlightID']} | {flight['From']}→{flight['To']} | {flight['BeginTime']}-{flight['EndTime']} | {flight['Cost']}元")
            
            # 返程交通
            if return_transport['trains'] or return_transport['flights']:
                context_parts.append(f"【返程 {target_city}→{start_city}】")
                
                if return_transport['trains']:
                    context_parts.append("火车选项:")
                    for i, train in enumerate(return_transport['trains'][:5]):
                        context_parts.append(f"  {i+1}. TrainID:{train['TrainID']} | {train['From']}→{train['To']} | {train['BeginTime']}-{train['EndTime']} | {train['Cost']}元")
                
                if return_transport['flights']:
                    context_parts.append("航班选项:")
                    for i, flight in enumerate(return_transport['flights'][:3]):
                        context_parts.append(f"  {i+1}. FlightID:{flight['FlightID']} | {flight['From']}→{flight['To']} | {flight['BeginTime']}-{flight['EndTime']} | {flight['Cost']}元")
            
            # 添加重要提醒
            context_parts.append("=== 重要提醒 ===")
            context_parts.append(f"必须生成完整的{parsed_query['days']}天行程，每天都要有活动")
            if parsed_query["days"] > 1:
                context_parts.append(f"{parsed_query['days']}天旅行必须安排{parsed_query['days']-1}晚住宿（accommodation类型）")
            context_parts.append("最后一天必须安排返程交通（train/airplane），type和ID必须匹配")
            context_parts.append("景点必须在开放时间内游览")
            context_parts.append("严格区分类型：attraction=景点，lunch/dinner/breakfast=餐厅")
            context_parts.append("餐厅不能重复，每个餐厅在整个行程中只能出现一次")
            context_parts.append("所有position字段不能为空")
            context_parts.append("transports必须是对象数组，格式：[{{start,end,mode,start_time,end_time,cost,distance,tickets}}]")
            context_parts.append("不能使用字符串数组如['地铁','地铁']，必须是完整对象")
            context_parts.append("住宿费用计算：cost = price × rooms（房间价格，不乘以人数）")
            context_parts.append("其他费用计算：cost = price × people_number")
            context_parts.append("火车TrainID必须与数据库完全匹配")
            context_parts.append("价格必须使用数据库真实数据，不能编造")
            context_parts.append("")
            
            # 添加约束提醒
            if constraints.get('preference_constraints') or constraints.get('attraction_preferences'):
                context_parts.append("=== 用户约束提醒 ===")
                
                # 突出显示必须景点要求
                if constraints.get('attraction_preferences'):
                    required_attractions = constraints['attraction_preferences']
                    context_parts.append(f"**必须包含景点**: {', '.join(required_attractions)}")
                    context_parts.append("这些景点必须在行程中出现，否则不满足用户要求！")
                    
                    # 显示景点逻辑关系
                    attraction_logic = constraints.get('attraction_logic', '')
                    if attraction_logic:
                        context_parts.append(f"🧠 **景点逻辑**: {attraction_logic}")
                    context_parts.append("")
                
                # 显示禁止景点
                if constraints.get('forbidden_attractions'):
                    forbidden_attractions = constraints['forbidden_attractions']
                    context_parts.append(f"🚫 **禁止景点**: {', '.join(forbidden_attractions)}")
                    context_parts.append("")
                
                for constraint in constraints.get('preference_constraints', []):
                    context_parts.append(f"- {constraint}")
                context_parts.append("")
            
            return "\n".join(context_parts)
            
        except Exception as e:
            print(f"上下文检索失败: {e}")
            return "暂无相关信息"
    
    def _generate_itinerary(self, parsed_query: Dict[str, Any], constraints: Dict[str, Any], context_info: str) -> List[Dict[str, Any]]:
        """新三阶段分天生成旅行行程"""
        try:
            print("🚀 开始新三阶段分天行程生成...")
            
            # 第一阶段：确定交通边界和时间约束
            print("   第一阶段：确定交通边界和时间约束...")
            transport_boundaries = self._determine_transport_boundaries(parsed_query)
            
            # 第二阶段：分天规划和信息收集
            print("   📅 第二阶段：分天规划和信息收集...")
            daily_plans = self._plan_daily_requirements(parsed_query, constraints, transport_boundaries)
            
            # 第三阶段：逐天精确生成
            print("   ✨ 第三阶段：逐天精确生成...")
            final_itinerary = self._generate_day_by_day(parsed_query, constraints, daily_plans, transport_boundaries)
            
            return final_itinerary
                
        except Exception as e:
            print(f"行程生成失败: {e}")
            print("=" * 50)
            print("异常详情:")
            import traceback
            traceback.print_exc()
            print("=" * 50)
            return self._generate_fallback_itinerary(parsed_query)
    
    def _determine_transport_boundaries(self, parsed_query: Dict[str, Any]) -> Dict[str, Any]:
        """第一阶段：确定交通边界和时间约束"""
        start_city = parsed_query["start_city"]
        target_city = parsed_query["target_city"]
        days = parsed_query["days"]
        people_number = parsed_query["people_number"]  # 获取人数
        
        # 获取去程交通信息 - 传入天数和人数参数
        outbound_transport = self._get_best_outbound_transport(start_city, target_city, days, people_number)
        
        # 关键修复：获取返程交通时，传入去程信息以便计算剩余预算
        return_transport = self._get_best_return_transport(target_city, start_city, days, people_number, outbound_transport)
        
        # 计算时间边界
        day1_available_start = None
        day1_available_end = None
        last_day_available_start = "06:00"
        last_day_available_end = None
        
        if outbound_transport:
            arrival_time = outbound_transport["end_time"]
            # 到达后至少需要30分钟处理交通到酒店
            arrival_hour, arrival_min = map(int, arrival_time.split(":"))
            available_hour = arrival_hour + (arrival_min + 30) // 60
            available_min = (arrival_min + 30) % 60
            day1_available_start = f"{available_hour:02d}:{available_min:02d}"
            day1_available_end = "23:59"
            
        if return_transport:
            departure_time = return_transport["start_time"]
            # 修复：出发前至少需要60分钟到达车站
            depart_hour, depart_min = map(int, departure_time.split(":"))
            # 正确计算：转换为总分钟数，减去60分钟，再转回时分
            total_minutes = depart_hour * 60 + depart_min
            available_total_minutes = max(0, total_minutes - 60)  # 确保不为负
            available_hour = available_total_minutes // 60
            available_min = available_total_minutes % 60
            last_day_available_end = f"{available_hour:02d}:{available_min:02d}"
        
        boundaries = {
            "outbound_transport": outbound_transport,
            "return_transport": return_transport,
            "day1_time_window": {
                "start": day1_available_start,
                "end": day1_available_end
            },
            "last_day_time_window": {
                "start": last_day_available_start,
                "end": last_day_available_end
            },
            "middle_days": list(range(2, days)) if days > 2 else []
        }
        
        print(f"   交通边界确定完成:")
        # 修复：支持火车和航班两种类型
        outbound_id = outbound_transport.get('TrainID') or outbound_transport.get('FlightID', '未知')
        return_id = return_transport.get('TrainID') or return_transport.get('FlightID', '未知')
        print(f"      去程: {outbound_id} {outbound_transport['start_time']}-{outbound_transport['end_time']}")
        print(f"      返程: {return_id} {return_transport['start_time']}-{return_transport['end_time']}")
        print(f"      第1天可用时间: {day1_available_start}-{day1_available_end}")
        print(f"      最后1天可用时间: {last_day_available_start}-{last_day_available_end}")
        
        return boundaries
    
    def _is_transport_mode_allowed(self, mode: str, direction: str = "去程") -> bool:
        """检查交通方式是否被约束允许（简化版本）
        
        Args:
            mode: 交通方式（train/flight）
            direction: 方向（去程/返程）
        
        Returns:
            是否允许使用该交通方式
        """
        # 简化设计：只需要检查对应方向的字段
        if direction == "去程" or direction == "outbound":
            required_mode = self.constraints.get("outbound_transport_mode")
        elif direction == "返程" or direction == "return":
            required_mode = self.constraints.get("inbound_transport_mode")
        else:
            # 未知方向，默认允许
            return True
        
        # 如果没有指定，允许所有
        if required_mode is None:
            return True
        
        # 关键修复：归一化交通方式名称 - "airplane" 和 "flight" 是同义词
        normalized_mode = "flight" if mode == "airplane" else mode
        normalized_required = "flight" if required_mode == "airplane" else required_mode
        
        # 检查是否匹配要求的交通方式
        if normalized_mode == normalized_required:
            return True
        else:
            print(f"      {direction}要求使用 {required_mode}，不允许 {mode}")
            return False
    
    def _get_best_outbound_transport(self, start_city: str, target_city: str, days: int = 3, people_number: int = 2) -> Dict[str, Any]:
        """获取最佳去程交通 - 针对短途旅行优化时间选择"""
        try:
            # 检查交通方式约束
            can_use_train = self._is_transport_mode_allowed("train", "去程")
            can_use_flight = self._is_transport_mode_allowed("flight", "去程")
            
            # 获取跨城市交通预算
            transport_budget = self.constraints.get("transport_budget", {})
            intercity_budget = transport_budget.get("intercity_total") if transport_budget else None
            
            if intercity_budget:
                print(f"   去程交通约束: train={can_use_train}, flight={can_use_flight}, 总预算={intercity_budget}元({people_number}人)")
            else:
                print(f"   去程交通约束: train={can_use_train}, flight={can_use_flight}")
            
            # 根据约束选择交通方式
            transport_result = self.rag_retriever.load_transport_direct(start_city, target_city)
            
            # 优先选择火车（如果允许）
            transport_data = []
            if can_use_train:
                transport_data = transport_result.get("trains", [])
                
                # 关键修复：先过滤掉Cost为None的班次（数据质量问题）
                if transport_data:
                    original_count = len(transport_data)
                    transport_data = [t for t in transport_data if t.get("Cost") is not None]
                    if len(transport_data) < original_count:
                        print(f"   过滤掉{original_count - len(transport_data)}个价格缺失的去程班次")
                
                # 关键修复：预算计算必须考虑人数！
                if intercity_budget and transport_data:
                    # 总预算 = 往返 × 人数
                    # 单程预算 = 总预算 / (2 × 人数)
                    per_ticket_budget = intercity_budget / (2.0 * people_number)
                    print(f"   预算过滤：单程单人≤{per_ticket_budget:.0f}元（总预算{intercity_budget}元/{people_number}人/往返）")
                    original_count = len(transport_data)
                    # 打印前3个班次的价格
                    for i, t in enumerate(transport_data[:3]):
                        cost = t.get('Cost', 0) or 0
                        total_cost = cost * people_number
                        print(f"      {i+1}. {t.get('TrainID', '?')} 单价:{cost}元 × {people_number}人 = {total_cost}元")
                    # 关键修复：过滤掉Cost为None的班次
                    transport_data = [t for t in transport_data if t.get("Cost") is not None and t.get("Cost") <= per_ticket_budget]
                    if len(transport_data) < original_count:
                        print(f"   过滤结果：{original_count}个班次 → {len(transport_data)}个班次")
                    else:
                        print(f"   所有{original_count}个班次都在预算范围内")
                
            if transport_data:
                # 短途旅行优化：选择当天到达的合适班次，优先早到达
                if days <= 2:
                    print(f"   短途旅行({days}天)，优先选择当天到达的早班次")
                    # 关键修复：优先选择当天到达的班次，判断逻辑基于时间合理性
                    print(f"   在{len(transport_data)}个班次中寻找当天到达的班次...")
                    
                    # ：第一轮优先寻找早到达（18点前）的班次，给第一天留足时间
                    print(f"   第一轮：寻找18点前到达的班次...")
                    for train in transport_data:
                        # 关键修复：先验证必要字段是否存在
                        if not train.get("BeginTime") or not train.get("EndTime") or not train.get("TrainID"):
                            continue
                        
                        departure_time = train["BeginTime"]
                        arrival_time = train["EndTime"]
                        
                        try:
                            departure_hour = int(departure_time.split(":")[0])
                            departure_minute = int(departure_time.split(":")[1])
                            arrival_hour = int(arrival_time.split(":")[0])
                            arrival_minute = int(arrival_time.split(":")[1])
                            
                            departure_minutes = departure_hour * 60 + departure_minute
                            arrival_minutes = arrival_hour * 60 + arrival_minute
                            
                            # 判断是否当天到达：到达时间 > 出发时间（同一天内）
                            if arrival_minutes > departure_minutes and arrival_hour < 24:
                                # 关键：优先选择早到达的班次（8-18点），给第一天留时间
                                if 8 <= arrival_hour < 18:  # 上午8点到下午6点到达
                                    print(f"   找到早到达班次: {train['TrainID']} {departure_time}-{arrival_time} (持续{train['Duration']}小时, 价格:{train.get('Cost', 0)}元)")
                                    return {
                                        "type": "train",
                                        "TrainID": train["TrainID"],
                                        "start": train["From"],
                                        "end": train["To"],
                                        "start_time": train["BeginTime"],
                                        "end_time": train["EndTime"],
                                        "price": train["Cost"],
                                        "duration": train["Duration"]
                                    }
                        except ValueError:
                            continue
                    
                    # 第二轮：寻找20点前到达的班次
                    print(f"   第二轮：寻找20点前到达的班次...")
                    for train in transport_data:
                        if not train.get("BeginTime") or not train.get("EndTime") or not train.get("TrainID"):
                            continue
                        
                        departure_time = train["BeginTime"]
                        arrival_time = train["EndTime"]
                        
                        try:
                            departure_hour = int(departure_time.split(":")[0])
                            departure_minute = int(departure_time.split(":")[1])
                            arrival_hour = int(arrival_time.split(":")[0])
                            arrival_minute = int(arrival_time.split(":")[1])
                            
                            departure_minutes = departure_hour * 60 + departure_minute
                            arrival_minutes = arrival_hour * 60 + arrival_minute
                            
                            # 当天到达 且 20点前到达
                            if arrival_minutes > departure_minutes and arrival_hour < 24:
                                if 8 <= arrival_hour < 20:
                                    print(f"   找到当天到达班次: {train['TrainID']} {departure_time}-{arrival_time} (持续{train['Duration']}小时, 价格:{train.get('Cost', 0)}元)")
                                    return {
                                        "type": "train",
                                        "TrainID": train["TrainID"],
                                        "start": train["From"],
                                        "end": train["To"],
                                        "start_time": train["BeginTime"],
                                        "end_time": train["EndTime"],
                                        "price": train["Cost"],
                                        "duration": train["Duration"]
                                    }
                        except ValueError:
                            continue
                    
                    # 第三轮：如果前两轮没找到，寻找任何当天到达的班次
                    print(f"   第三轮：寻找任何当天到达的班次...")
                    for train in transport_data:
                        # 关键修复：先验证必要字段
                        if not train.get("BeginTime") or not train.get("EndTime") or not train.get("TrainID"):
                            continue
                        
                        departure_time = train["BeginTime"]
                        arrival_time = train["EndTime"]
                        
                        try:
                            departure_hour = int(departure_time.split(":")[0])
                            departure_minute = int(departure_time.split(":")[1])
                            arrival_hour = int(arrival_time.split(":")[0])
                            arrival_minute = int(arrival_time.split(":")[1])
                            
                            departure_minutes = departure_hour * 60 + departure_minute
                            arrival_minutes = arrival_hour * 60 + arrival_minute
                            
                            # 当天到达的判断
                            if arrival_minutes > departure_minutes and arrival_hour < 24:
                                print(f"   找到当天到达班次: {train['TrainID']} {departure_time}-{arrival_time}")
                                return {
                                    "type": "train",
                                    "TrainID": train["TrainID"],
                                    "start": train["From"],
                                    "end": train["To"],
                                    "start_time": train["BeginTime"],
                                    "end_time": train["EndTime"],
                                    "price": train["Cost"],
                                    "duration": train["Duration"]
                                }
                        except ValueError:
                            continue
                    
                    # 第三轮：如果仍然没找到，打印所有班次信息进行调试
                    print(f"   未找到当天到达的班次，打印前10个班次信息：")
                    for i, train in enumerate(transport_data[:10]):
                        print(f"      {i+1}. {train['TrainID']}: {train['BeginTime']}-{train['EndTime']} (时长:{train['Duration']}h)")
                    
                    # 强制选择第一个班次（作为备用方案）
                    if transport_data:
                        train = transport_data[0]
                        print(f"   强制选择第一个班次: {train['TrainID']} {train['BeginTime']}-{train['EndTime']}")
                        return {
                            "type": "train",
                            "TrainID": train["TrainID"],
                            "start": train["From"],
                            "end": train["To"],
                            "start_time": train["BeginTime"],
                            "end_time": train["EndTime"],
                            "price": train["Cost"],
                            "duration": train["Duration"]
                        }
                else:
                    # 长途旅行：选择下午或晚上到达的班次，避免太早到达
                    for train in transport_data:
                        # 关键修复：先验证必要字段
                        if not train.get("EndTime") or not train.get("TrainID"):
                            continue
                        
                        arrival_hour = int(train["EndTime"].split(":")[0])
                        if 14 <= arrival_hour <= 23:  # 下午2点到晚上11点到达
                            return {
                                "type": "train",
                                "TrainID": train["TrainID"],
                                "start": train["From"],
                                "end": train["To"],
                                "start_time": train["BeginTime"],
                                "end_time": train["EndTime"],
                                "price": train["Cost"],
                                "duration": train["Duration"]
                            }
                
                # 如果没有找到合适时间的，选择第一个
                if transport_data:
                    train = transport_data[0]
                    return {
                        "type": "train",
                        "TrainID": train["TrainID"],
                        "start": train["From"],
                        "end": train["To"],
                        "start_time": train["BeginTime"],
                        "end_time": train["EndTime"],
                        "price": train["Cost"],
                        "duration": train["Duration"]
                    }
            
            # 如果火车不可用或没找到合适班次，尝试航班
            if not transport_data and can_use_flight:
                print(f"   火车不可用，尝试航班...")
                flight_data = transport_result.get("flights", [])
                
                # 关键修复：如果有预算约束，过滤掉超预算的航班（考虑人数）
                if intercity_budget and flight_data:
                    per_ticket_budget = intercity_budget / (2.0 * people_number)
                    print(f"   预算过滤航班：单程单人≤{per_ticket_budget:.0f}元")
                    original_count = len(flight_data)
                    # 关键修复：过滤掉Cost为None的航班
                    flight_data = [f for f in flight_data if f.get("Cost") is not None and f.get("Cost") <= per_ticket_budget]
                    if len(flight_data) < original_count:
                        print(f"   过滤结果：{original_count}个航班 → {len(flight_data)}个航班")
                
                if flight_data:
                    # 短途旅行优先选择合理时间的航班
                    selected_flight = None
                    
                    if days <= 2:
                        # 短途旅行：优先选择早到达的航班，给第一天留更多时间
                        # 优先选择上午或中午到达的航班（到达时间8:00-14:00）
                        for flight in flight_data:
                            arrival_hour = int(flight["EndTime"].split(":")[0])
                            if 8 <= arrival_hour <= 14:
                                selected_flight = flight
                                print(f"   选择去程航班（早到达）: {flight['FlightID']} {flight['BeginTime']}-{flight['EndTime']}")
                                break
                    
                    # 如果没找到合适时间的，选择第一个白天航班
                    if not selected_flight:
                        for flight in flight_data:
                            departure_hour = int(flight["BeginTime"].split(":")[0])
                            arrival_hour = int(flight["EndTime"].split(":")[0])
                            if 6 <= departure_hour <= 22 and 6 <= arrival_hour <= 23:
                                selected_flight = flight
                                print(f"   选择去程航班（白天）: {flight['FlightID']} {flight['BeginTime']}-{flight['EndTime']}")
                                break
                    
                    # 实在没有合适的，才选择第一个
                    if not selected_flight:
                        selected_flight = flight_data[0]
                        print(f"   选择去程航班（首个可用）: {selected_flight['FlightID']} {selected_flight['BeginTime']}-{selected_flight['EndTime']}")
                    
                    return {
                        "type": "airplane",
                        "FlightID": selected_flight["FlightID"],
                        "start": selected_flight["From"],
                        "end": selected_flight["To"],
                        "start_time": selected_flight["BeginTime"],
                        "end_time": selected_flight["EndTime"],
                        "price": selected_flight["Cost"],
                        "duration": selected_flight.get("Duration", 2.0)
                    }
        except Exception as e:
            print(f"获取去程交通失败: {e}")
            
        # 修复：备用方案使用合理的默认值（避免硬编码错误车次）
        print(f"   所有交通方式都不可用，使用备用方案（可能不准确）")
        return {
            "type": "train",
            "TrainID": "FALLBACK_TRAIN",  # 使用明确的标识避免ID冲突
            "start": f"{start_city}站",
            "end": f"{target_city}站",
            "start_time": "08:00",
            "end_time": "20:00",  # 假设12小时行程
            "price": 500.0,  # 保守估算
            "duration": 12.0
        }
    
    def _get_best_return_transport(self, start_city: str, target_city: str, days: int = 3, people_number: int = 2, outbound_transport: Dict[str, Any] = None) -> Dict[str, Any]:
        """获取最佳返程交通 - 针对短途旅行优化时间选择
        
        Args:
            outbound_transport: 去程交通信息，用于计算剩余预算
        """
        try:
            # 检查交通方式约束
            can_use_train = self._is_transport_mode_allowed("train", "返程")
            can_use_flight = self._is_transport_mode_allowed("flight", "返程")
            
            # 获取跨城市交通预算
            transport_budget = self.constraints.get("transport_budget", {})
            intercity_budget = transport_budget.get("intercity_total") if transport_budget else None
            
            # 关键修复：如果有去程信息，计算剩余预算
            available_budget = intercity_budget
            if intercity_budget and outbound_transport:
                outbound_cost = outbound_transport.get("price", 0) * people_number
                available_budget = intercity_budget - outbound_cost
                print(f"   返程交通约束: train={can_use_train}, flight={can_use_flight}, 剩余预算={available_budget:.0f}元(总{intercity_budget}元-去程{outbound_cost:.0f}元)")
            elif intercity_budget:
                print(f"   返程交通约束: train={can_use_train}, flight={can_use_flight}, 总预算={intercity_budget}元({people_number}人)")
            else:
                print(f"   返程交通约束: train={can_use_train}, flight={can_use_flight}")
            
            # 根据约束选择交通方式
            transport_result = self.rag_retriever.load_transport_direct(start_city, target_city)
            
            # 优先选择火车（如果允许）
            transport_data = []
            if can_use_train:
                transport_data = transport_result.get("trains", [])
                
                # 关键修复：先过滤掉Cost为None的班次（数据质量问题）
                if transport_data:
                    original_count = len(transport_data)
                    transport_data = [t for t in transport_data if t.get("Cost") is not None]
                    if len(transport_data) < original_count:
                        print(f"   过滤掉{original_count - len(transport_data)}个价格缺失的返程班次")
                
                # 关键修复：预算计算必须考虑去程花费！
                if available_budget and transport_data:
                    per_ticket_budget = available_budget / people_number
                    print(f"   预算过滤：单程单人≤{per_ticket_budget:.0f}元（剩余预算{available_budget:.0f}元/{people_number}人）")
                    original_count = len(transport_data)
                    # 关键修复：过滤掉Cost为None的班次
                    transport_data = [t for t in transport_data if t.get("Cost") is not None and t.get("Cost") <= per_ticket_budget]
                    if len(transport_data) < original_count:
                        print(f"   过滤结果：{original_count}个班次 → {len(transport_data)}个班次")
            if transport_data:
                # 短途旅行优化：选择当天出发且当天或次日到达的合适班次，优先晚出发
                if days <= 2:
                    print(f"   短途旅行({days}天)，选择当天出发的合适班次")
                    # 关键修复：优先选择当天出发且合理到达的班次
                    print(f"   在{len(transport_data)}个返程班次中寻找合适的班次...")
                    
                    # ：第一轮优先寻找17-20点出发的班次，给最后一天留足时间
                    print(f"   第一轮：寻找17-20点出发的班次...")
                    for train in transport_data:
                        # 关键修复：先验证必要字段
                        if not train.get("BeginTime") or not train.get("EndTime") or not train.get("TrainID"):
                            continue
                        
                        departure_time = train["BeginTime"]
                        arrival_time = train["EndTime"]
                        
                        try:
                            departure_hour = int(departure_time.split(":")[0])
                            departure_minute = int(departure_time.split(":")[1])
                            arrival_hour = int(arrival_time.split(":")[0])
                            arrival_minute = int(arrival_time.split(":")[1])
                            
                            departure_minutes = departure_hour * 60 + departure_minute
                            arrival_minutes = arrival_hour * 60 + arrival_minute
                            
                            # 判断逻辑：当天出发，允许次日到达
                            if departure_hour < 24:  # 当天出发
                                # 如果是当天到达（到达时间 > 出发时间）
                                if arrival_minutes > departure_minutes and arrival_hour < 24:
                                    # 关键：优先选择晚出发的班次（17-20点），给最后一天留足时间
                                    if 17 <= departure_hour <= 20:
                                        print(f"   找到晚出发班次: {train['TrainID']} {departure_time}-{arrival_time} (价格:{train.get('Cost', 0)}元)")
                                        return {
                                            "type": "train",
                                            "TrainID": train["TrainID"],
                                            "start": train["From"],
                                            "end": train["To"],
                                            "start_time": train["BeginTime"],
                                            "end_time": train["EndTime"],
                                            "price": train["Cost"],
                                            "duration": train["Duration"]
                                        }
                        except ValueError:
                            continue
                    
                    # 第二轮：寻找15-20点出发的班次
                    print(f"   第二轮：寻找15-20点出发的班次...")
                    for train in transport_data:
                        if not train.get("BeginTime") or not train.get("EndTime") or not train.get("TrainID"):
                            continue
                        
                        departure_time = train["BeginTime"]
                        arrival_time = train["EndTime"]
                        
                        try:
                            departure_hour = int(departure_time.split(":")[0])
                            departure_minute = int(departure_time.split(":")[1])
                            arrival_hour = int(arrival_time.split(":")[0])
                            arrival_minute = int(arrival_time.split(":")[1])
                            
                            departure_minutes = departure_hour * 60 + departure_minute
                            arrival_minutes = arrival_hour * 60 + arrival_minute
                            
                            # 当天出发 且 当天到达
                            if departure_hour < 24:
                                if arrival_minutes > departure_minutes and arrival_hour < 24:
                                    if 15 <= departure_hour <= 20:
                                        print(f"   找到下午出发班次: {train['TrainID']} {departure_time}-{arrival_time} (价格:{train.get('Cost', 0)}元)")
                                        return {
                                            "type": "train",
                                            "TrainID": train["TrainID"],
                                            "start": train["From"],
                                            "end": train["To"],
                                            "start_time": train["BeginTime"],
                                            "end_time": train["EndTime"],
                                            "price": train["Cost"],
                                            "duration": train["Duration"]
                                        }
                        except ValueError:
                            continue
                    
                    # 第三轮：优先选择14点后出发的班次（给上午+午餐留足够时间）
                    print(f"   第三轮：寻找14点后出发的班次...")
                    for train in transport_data:
                        # 关键修复：先验证必要字段
                        if not train.get("BeginTime") or not train.get("TrainID"):
                            continue
                        
                        departure_time = train["BeginTime"]
                        try:
                            departure_hour = int(departure_time.split(":")[0])
                            # 短途旅行：优先选择14点后出发，给上午+午餐留足时间
                            if 14 <= departure_hour < 24:  # 下午或晚上出发
                                print(f"   选择下午出发班次: {train['TrainID']} {departure_time}-{train['EndTime']}")
                                return {
                                    "type": "train",
                                    "TrainID": train["TrainID"],
                                    "start": train["From"],
                                    "end": train["To"],
                                    "start_time": train["BeginTime"],
                                    "end_time": train["EndTime"],
                                    "price": train["Cost"],
                                    "duration": train["Duration"]
                                }
                        except ValueError:
                            continue
                    
                    # 第三轮：如果还没找到，选择12点后的班次
                    print(f"   第二轮未找到，寻找中午后出发的班次（12点后）...")
                    for train in transport_data:
                        # 关键修复：先验证必要字段
                        if not train.get("BeginTime") or not train.get("TrainID"):
                            continue
                        
                        departure_time = train["BeginTime"]
                        try:
                            departure_hour = int(departure_time.split(":")[0])
                            if 12 <= departure_hour < 24:  # 中午后出发
                                print(f"   选择中午后出发班次: {train['TrainID']} {departure_time}-{train['EndTime']}")
                                return {
                                    "type": "train",
                                    "TrainID": train["TrainID"],
                                    "start": train["From"],
                                    "end": train["To"],
                                    "start_time": train["BeginTime"],
                                    "end_time": train["EndTime"],
                                    "price": train["Cost"],
                                    "duration": train["Duration"]
                                }
                        except ValueError:
                            continue
                    
                    # 第四轮：最后才选择任何当天出发的班次
                    print(f"   第三轮未找到，选择任何当天出发的班次...")
                    for train in transport_data:
                        # 关键修复：先验证必要字段
                        if not train.get("BeginTime") or not train.get("TrainID"):
                            continue
                        
                        departure_time = train["BeginTime"]
                        try:
                            departure_hour = int(departure_time.split(":")[0])
                            if departure_hour < 24:  # 当天出发
                                print(f"   选择早班次: {train['TrainID']} {departure_time}-{train['EndTime']}（可能时间紧张）")
                                return {
                                    "type": "train",
                                    "TrainID": train["TrainID"],
                                    "start": train["From"],
                                    "end": train["To"],
                                    "start_time": train["BeginTime"],
                                    "end_time": train["EndTime"],
                                    "price": train["Cost"],
                                    "duration": train["Duration"]
                                }
                        except ValueError:
                            continue
                else:
                    # 长途旅行：选择上午或中午出发的班次，给上午留出游览时间
                    for train in transport_data:
                        # 关键修复：先验证必要字段
                        if not train.get("BeginTime") or not train.get("TrainID"):
                            continue
                        
                        departure_hour = int(train["BeginTime"].split(":")[0])
                        if 8 <= departure_hour <= 14:  # 上午8点到下午2点出发
                            return {
                                "type": "train",
                                "TrainID": train["TrainID"],
                                "start": train["From"],
                                "end": train["To"],
                                "start_time": train["BeginTime"],
                                "end_time": train["EndTime"],
                                "price": train["Cost"],
                                "duration": train["Duration"]
                            }
                
                # 如果没有合适时间的，选择第一个
                if transport_data:
                    train = transport_data[0]
                    return {
                        "type": "train",
                        "TrainID": train["TrainID"],
                        "start": train["From"],
                        "end": train["To"],
                        "start_time": train["BeginTime"],
                        "end_time": train["EndTime"],
                        "price": train["Cost"],
                        "duration": train["Duration"]
                    }
            
            # 如果火车不可用或没找到合适班次，尝试航班
            if not transport_data and can_use_flight:
                print(f"   火车不可用，尝试航班...")
                flight_data = transport_result.get("flights", [])
                
                # 关键修复：如果有预算约束，过滤掉超预算的航班（考虑去程花费）
                if available_budget and flight_data:
                    per_ticket_budget = available_budget / people_number
                    print(f"   预算过滤航班：单程单人≤{per_ticket_budget:.0f}元（剩余预算）")
                    original_count = len(flight_data)
                    # 关键修复：过滤掉Cost为None的航班
                    flight_data = [f for f in flight_data if f.get("Cost") is not None and f.get("Cost") <= per_ticket_budget]
                    if len(flight_data) < original_count:
                        print(f"   过滤结果：{original_count}个航班 → {len(flight_data)}个航班")
                
                if flight_data:
                    # 短途旅行优先选择合理时间的航班（避免凌晨航班）
                    selected_flight = None
                    
                    if days <= 2:
                        # 短途旅行：优先选择下午或晚上的航班（14:00-23:00）
                        for flight in flight_data:
                            departure_hour = int(flight["BeginTime"].split(":")[0])
                            if 14 <= departure_hour <= 23:
                                selected_flight = flight
                                print(f"   选择返程航班（下午/晚上）: {flight['FlightID']} {flight['BeginTime']}-{flight['EndTime']}")
                                break
                    
                    # 如果没找到合适时间的，选择第一个非凌晨航班
                    if not selected_flight:
                        for flight in flight_data:
                            departure_hour = int(flight["BeginTime"].split(":")[0])
                            if 6 <= departure_hour <= 23:  # 避免凌晨航班
                                selected_flight = flight
                                print(f"   选择返程航班（白天）: {flight['FlightID']} {flight['BeginTime']}-{flight['EndTime']}")
                                break
                    
                    # 实在没有合适的，才选择第一个
                    if not selected_flight:
                        selected_flight = flight_data[0]
                        print(f"   选择返程航班（首个可用）: {selected_flight['FlightID']} {selected_flight['BeginTime']}-{selected_flight['EndTime']}")
                    
                    return {
                        "type": "airplane",
                        "FlightID": selected_flight["FlightID"],
                        "start": selected_flight["From"],
                        "end": selected_flight["To"],
                        "start_time": selected_flight["BeginTime"],
                        "end_time": selected_flight["EndTime"],
                        "price": selected_flight["Cost"],
                        "duration": selected_flight.get("Duration", 2.0)
                    }
        except Exception as e:
            print(f"获取返程交通失败: {e}")
            
        # 修复：备用方案使用合理的默认值（避免硬编码错误车次）
        print(f"   所有交通方式都不可用，使用备用方案（可能不准确）")
        return {
            "type": "train",
            "TrainID": "FALLBACK_TRAIN_RETURN",  # 使用明确的标识避免ID冲突
            "start": f"{start_city}站",
            "end": f"{target_city}站",
            "start_time": "10:00",
            "end_time": "22:00",  # 假设12小时行程
            "price": 500.0,  # 保守估算
            "duration": 12.0
        }
    
    def _plan_daily_requirements(self, parsed_query: Dict[str, Any], constraints: Dict[str, Any], transport_boundaries: Dict[str, Any]) -> Dict[str, Any]:
        """第二阶段：通过规则进行快速分天规划和信息收集"""
        days = parsed_query["days"]
        target_city = parsed_query["target_city"]
        people_num = parsed_query["people_number"]
        
        # ：根据交通预算计算每天的最大移动距离约束
        max_distance_per_day = self._calculate_max_distance_from_budget(constraints, days, people_num)
        if max_distance_per_day:
            print(f"      根据交通预算，每天最大移动距离: {max_distance_per_day:.1f}km")
            constraints["max_distance_per_day"] = max_distance_per_day
        
        # 改用规则化规划，替代LLM（更快、更稳定）
        print(f"      ⚡ 使用规则化分天规划（快速模式）...")
        daily_plans = self._generate_daily_planning_by_rules(parsed_query, constraints, transport_boundaries)
        
        # 收集RAG信息
        print(f"      收集RAG信息...")
        all_required_activities = set()
        for plan in daily_plans.values():
            all_required_activities.update(plan.get("required_activities", []))
        
        rag_info = {}
        if "attraction" in all_required_activities:
            rag_info["attractions"] = self._get_filtered_attractions(target_city, constraints, max_items=100)  # 从50增加到100
        if any(meal in all_required_activities for meal in ["lunch", "dinner", "breakfast"]):
            rag_info["restaurants"] = self._get_filtered_restaurants(target_city, constraints, max_items=100, days=days, people_number=people_num)  # 传入天数和人数
        if "accommodation" in all_required_activities:
            # 关键修复：有预算约束时增加候选池，确保有足够选择
            accommodation_budget = constraints.get("accommodation_budget") or {}
            has_budget = accommodation_budget.get("total") is not None or accommodation_budget.get("per_night") is not None
            max_hotels = 20 if has_budget else 5  # 有预算约束时扩大到20个
            rag_info["accommodations"] = self._get_filtered_accommodations(target_city, people_num, constraints, max_items=max_hotels, days=days)
        
        # 关键修复：重新初始化POI选择器，传入预准备的数据和交通生成器
        self.poi_selector = StrictPOISelector(
            self.rag_retriever, 
            self.poi_api, 
            constraints,
            prepared_data=rag_info,  # 传入预准备的餐厅、景点列表
            transport_generator=self.transport_generator  # 传入交通生成器用于检查可达性
        )
        print(f"   POI选择器已更新，使用预准备的{len(rag_info.get('restaurants', []))}个餐厅，{len(rag_info.get('accommodations', []))}个酒店")
        
        # 为每天分配具体的RAG信息
        for day, plan in daily_plans.items():
            plan["rag_info"] = {
                "attractions": rag_info.get("attractions", []),
                "restaurants": rag_info.get("restaurants", []),
                "accommodations": rag_info.get("accommodations", [])
            }
        
        print(f"      分天规划完成，{len(daily_plans)}天计划")
        return daily_plans
    
    def _generate_daily_planning_by_rules(self, parsed_query: Dict[str, Any], constraints: Dict[str, Any], transport_boundaries: Dict[str, Any]) -> Dict[str, Any]:
        """新方法：使用规则化逻辑快速生成分天规划（替代LLM）"""
        days = parsed_query["days"]
        people_num = parsed_query["people_number"]
        daily_plans = {}
        
        # 第1天：根据到达时间决定活动
        outbound = transport_boundaries["outbound_transport"]
        arrival_time = outbound["end_time"]
        arrival_hour = int(arrival_time.split(":")[0])
        
        if arrival_hour >= 20:
            # 晚到达：只安排住宿
            daily_plans[1] = {
                "time_window": {
                    "start": arrival_time,
                    "end": "23:59"
                },
                "required_activities": ["accommodation"],
                "constraints": "第1天晚到达，只安排住宿",
                "rag_info": {}
            }
            print(f"         📅 第1天: 晚到达({arrival_time})，只安排住宿")
        
        elif days <= 2 and arrival_hour <= 13:
            # 短途旅行早到达：安排午餐+住宿
            daily_plans[1] = {
                "time_window": {
                    "start": arrival_time,
                    "end": "23:59"
                },
                "required_activities": ["lunch", "accommodation"],
                "constraints": "短途旅行第1天，安排午餐+住宿",
                "rag_info": {}
            }
            print(f"         📅 第1天: 短途早到达({arrival_time})，安排午餐+住宿")
        
        elif days <= 2 and arrival_hour < 20:
            # ：短途旅行下午到达（13-20点）：安排景点/晚餐+住宿
            daily_plans[1] = {
                "time_window": {
                    "start": arrival_time,
                    "end": "23:59"
                },
                "required_activities": ["attraction", "accommodation"],  # 景点+住宿
                "constraints": "短途旅行第1天下午到达，安排景点+住宿",
                "rag_info": {}
            }
            print(f"         📅 第1天: 短途下午到达({arrival_time})，安排景点+住宿")
        
        else:
            # 正常到达：只安排住宿
            daily_plans[1] = {
                "time_window": {
                    "start": arrival_time,
                    "end": "23:59"
                },
                "required_activities": ["accommodation"],
                "constraints": "第1天到达，安排住宿",
                "rag_info": {}
            }
            print(f"         📅 第1天: 正常到达({arrival_time})，安排住宿")
        
        # 中间天：固定模式（完整一天活动）
        for day in range(2, days):
            daily_plans[day] = {
                "time_window": {
                    "start": "06:00",
                    "end": "23:59"
                },
                "required_activities": ["attraction", "lunch", "attraction", "dinner", "accommodation"],
                "constraints": "完整一天，景点+用餐+住宿",
                "rag_info": {}
            }
            print(f"         📅 第{day}天: 完整一天活动")
        
        # 最后一天：根据出发时间决定活动
        if days > 1:
            return_transport = transport_boundaries["return_transport"]
            departure_time = return_transport["start_time"]
            departure_hour = int(departure_time.split(":")[0])
            
            if days <= 2 and departure_hour >= 14:
                # 修复：短途旅行晚出发，顺序应该是景点→午餐
                daily_plans[days] = {
                    "time_window": {
                        "start": "06:00",
                        "end": departure_time
                    },
                    "required_activities": ["attraction", "lunch"],  # 改为：先景点后午餐
                    "constraints": "短途旅行最后一天，景点+午餐",
                    "rag_info": {}
                }
                print(f"         📅 第{days}天: 短途晚出发({departure_time})，安排景点+午餐")
            
            elif departure_hour >= 10:
                # ：上午出发（10点后）：安排景点
                daily_plans[days] = {
                    "time_window": {
                        "start": "06:00",
                        "end": departure_time
                    },
                    "required_activities": ["attraction"],
                    "constraints": "最后一天上午出发，安排景点",
                    "rag_info": {}
                }
                print(f"         📅 第{days}天: 上午出发({departure_time})，安排景点")
            
            else:
                # 早班次（<10点）：只返程，时间不够安排活动
                daily_plans[days] = {
                    "time_window": {
                        "start": "06:00",
                        "end": departure_time
                    },
                    "required_activities": [],  # 空数组，不安排活动
                    "constraints": "最后一天早班次，只返程",
                    "rag_info": {}
                }
                print(f"         📅 第{days}天: 早班次出发({departure_time})，只返程")
        
        return daily_plans
    
    
    
    def _generate_day_by_day(self, parsed_query: Dict[str, Any], constraints: Dict[str, Any], daily_plans: Dict[str, Any], transport_boundaries: Dict[str, Any]) -> List[Dict[str, Any]]:
        """第三阶段：使用策略模式的天规划器 - 简化后的版本"""
        days = parsed_query["days"]
        people_num = parsed_query["people_number"]
        target_city = parsed_query["target_city"]
        
        # 将target_city添加到constraints中，供选择器使用
        constraints["target_city"] = target_city
        
        print(f"   第三阶段：使用新的天规划器架构 ({days}天)")
        
        # 关键修复：重置交通生成器的累计费用（新行程开始）
        self.transport_generator.reset_accumulated_cost()
        
        # 创建规划上下文
        context = PlanningContext(
            target_city=target_city,
            people_number=people_num,
            days=days,
            constraints=constraints,
            transport_boundaries=transport_boundaries,
            used_pois=UsedPOIs(),
            accumulated_costs=AccumulatedCosts(),
            current_location=None,
            poi_selector=self.poi_selector,
            transport_generator=self.transport_generator
        )
        
        itinerary = []
        
        for day in range(1, days + 1):
            print(f"      规划第{day}天详细行程...")
            
            # 🆕 使用策略模式选择合适的规划器
            if day == 1:
                planner = FirstDayPlanner(context)
            elif day == days:
                planner = LastDayPlanner(context)
            else:
                planner = MiddleDayPlanner(context)
            
            # 执行规划
            day_activities = planner.plan(daily_plans.get(day, {}))
            
            if not day_activities:
                print(f"      第{day}天活动规划为空，跳过")
                continue
            
            # 更新当前位置（跨天跟踪）
            if day_activities:
                last_activity = day_activities[-1]
                context.current_location = last_activity.get("position", last_activity.get("end", context.current_location))
            
            # 转换为JSON格式
            day_json = self._convert_plan_to_json(day, day_activities, people_num)
            if day_json:
                itinerary.append(day_json)
        
        print(f"      新天规划器生成完成")
        return itinerary
    
    # ============================================================================
    # 🗑️ 已废弃的旧方法 - 已由 day_planners.py 中的类替代
    # 保留这些代码仅供参考，可以在确认新架构稳定后删除
    # ============================================================================
    
    def _plan_day1_activities(self, transport_boundaries: Dict[str, Any], daily_plan: Dict[str, Any], people_num: int, used_accommodations: set, used_restaurants: set, constraints: Dict[str, Any], days: int, used_attractions: set = None) -> List[Dict[str, Any]]:
        """调用新方法"""
        return self._plan_day1_activities_new(transport_boundaries, daily_plan, people_num, used_accommodations, used_restaurants, constraints, days, used_attractions)
    
    def _plan_last_day_activities(self, transport_boundaries: Dict[str, Any], daily_plan: Dict[str, Any], people_num: int, start_location: str, used_attractions: set, used_restaurants: set, constraints: Dict[str, Any], days: int) -> List[Dict[str, Any]]:
        """规划最后一天活动：简单活动 + 返程交通
        
        注意：此方法将被_plan_last_day_activities_new替代
        """
        # 直接调用新方法
        return self._plan_last_day_activities_new(transport_boundaries, daily_plan, people_num, start_location, used_attractions, used_restaurants, constraints, days)
        
    def _plan_middle_day_activities(self, daily_plan: Dict[str, Any], people_num: int, start_location: str, constraints: Dict[str, Any], used_attractions: set, used_restaurants: set, used_accommodations: set = None, accumulated_accommodation_cost: float = 0.0) -> List[Dict[str, Any]]:
        """规划中间天活动：顺序规划，绝不生成train
        
        注意：此方法将被_plan_middle_day_activities_new替代
        """
        # 直接调用新方法
        return self._plan_middle_day_activities_new(daily_plan, people_num, start_location, constraints, used_attractions, used_restaurants, used_accommodations, accumulated_accommodation_cost)
        
    
    # 🗑️ 已删除：使用 TimeUtils 替代
    # - _add_buffer_time() → TimeUtils.add_minutes()
    # - _time_to_minutes() → TimeUtils.to_minutes()
    
    def _normalize_time(self, time_str: str) -> str:
        """智能正常化时间字符串"""
        try:
            hour, minute = map(int, time_str.split(":"))
            
            # 如果小时数超过24，转换为次日时间
            if hour >= 24:
                hour = hour % 24
                # 如果转换后的时间看起来合理（比如25:30变成01:30），则转换
                # 否则保持原样（避免破坏长时间跨度）
                if hour < 6:  # 只有在凌晨时间才转换，避免破坏白天时间
                    return f"{hour:02d}:{minute:02d}"
            
            return time_str
        except:
            return time_str
    
    
    def _validate_meal_time(self, start_time: str, end_time: str) -> bool:
        """验证就餐时间是否在规定范围内"""
        start_minutes = TimeUtils.to_minutes(start_time)
        end_minutes = TimeUtils.to_minutes(end_time)
        
        # 午餐时间：11:00-14:00 (660-840分钟)
        lunch_start, lunch_end = 11*60, 14*60
        # 晚餐时间：17:00-20:00 (1020-1200分钟)
        dinner_start, dinner_end = 17*60, 20*60
        
        # 检查是否在午餐或晚餐时间段内
        is_lunch = lunch_start <= start_minutes and end_minutes <= lunch_end
        is_dinner = dinner_start <= start_minutes and end_minutes <= dinner_end
        
        return is_lunch or is_dinner
    
    def _validate_activity_opening_hours(self, activity_name: str, start_time: str, end_time: str, activity_type: str) -> bool:
        """验证活动时间是否在营业时间内"""
        try:
            start_minutes = TimeUtils.to_minutes(start_time)
            end_minutes = TimeUtils.to_minutes(end_time)
            
            # 获取营业时间信息
            if activity_type in ["attraction"]:
                # 从景点数据中获取开放时间
                attraction_info = self._get_attraction_info(activity_name)
                if attraction_info:
                    open_time = attraction_info.get("opentime", "00:00")
                    close_time = attraction_info.get("endtime", "24:00")
                else:
                    return True  # 如果找不到信息，假设可用
            elif activity_type in ["lunch", "dinner", "restaurant"]:
                # 从餐厅数据中获取营业时间
                restaurant_info = self._get_restaurant_info(activity_name)
                if restaurant_info:
                    open_time = restaurant_info.get("opentime", "00:00")
                    close_time = restaurant_info.get("endtime", "24:00")
                else:
                    return True  # 如果找不到信息，假设可用
            else:
                return True  # 其他类型活动不验证
            
            open_minutes = TimeUtils.to_minutes(open_time)
            close_minutes = TimeUtils.to_minutes(close_time)
            
            # 处理跨天营业的情况
            if close_minutes < open_minutes:  # 跨天营业，如23:00-06:00
                # 活动时间在当天晚上或次日早上都可以
                is_valid = (start_minutes >= open_minutes or end_minutes <= close_minutes) and \
                          (start_minutes < end_minutes or end_minutes <= close_minutes)
            else:  # 正常营业，如09:00-21:00
                is_valid = open_minutes <= start_minutes and end_minutes <= close_minutes
            
            if not is_valid:
                print(f"         营业时间冲突: {activity_name} 营业时间 {open_time}-{close_time}，安排时间 {start_time}-{end_time}")
            
            return is_valid
            
        except Exception as e:
            print(f"         营业时间验证异常: {e}")
            return True  # 出错时假设可用
    
    def _get_attraction_info(self, attraction_name: str) -> Optional[Dict[str, Any]]:
        """从RAG知识库中获取景点信息"""
        try:
            if hasattr(self, 'rag_retriever') and hasattr(self.rag_retriever, 'knowledge_base'):
                for city, attractions in self.rag_retriever.knowledge_base.get('attractions', {}).items():
                    for attraction in attractions:
                        if attraction.get('name') == attraction_name:
                            return attraction
            return None
        except Exception as e:
            print(f"         获取景点信息失败: {e}")
            return None
    
    def _get_restaurant_info(self, restaurant_name: str) -> Optional[Dict[str, Any]]:
        """从RAG知识库中获取餐厅信息"""
        try:
            if hasattr(self, 'rag_retriever') and hasattr(self.rag_retriever, 'knowledge_base'):
                for city, restaurants in self.rag_retriever.knowledge_base.get('restaurants', {}).items():
                    for restaurant in restaurants:
                        if restaurant.get('name') == restaurant_name:
                            return restaurant
            return None
        except Exception as e:
            print(f"         获取餐厅信息失败: {e}")
            return None
    
    def _create_real_transport_path(self, start: str, end: str, start_time: str, people_num: int) -> List[Dict[str, Any]]:
        """创建真实的交通路径 - 智能选择交通模式，确保与评测工具一致
        
        关键修复：遵守用户的交通约束，不使用被禁止的交通方式
        """
        print(f"         开始生成交通路径: {start} → {end}")
        
        if not start or not end or start == end:
            print(f"         无效参数: start='{start}', end='{end}'")
            return []
        
        # 获取用户交通约束
        forbidden_modes = set()
        if hasattr(self, 'constraints') and self.constraints:
            forbidden_modes = set(self.constraints.get("forbidden_innercity_transport_modes", []))
            if forbidden_modes:
                print(f"         🚫 禁止的交通方式: {forbidden_modes}")
            
        # 从POI数据库推断城市
        city = self._infer_city_from_location(start, end)
        print(f"         🏙️ 推断城市: {city}")
        
        try:
            from chinatravel.environment.tools.transportation.apis import Transportation
            transportation = Transportation()
            
            # 智能交通模式选择策略
            # 首先尝试获取准确的距离信息
            from chinatravel.environment.tools.poi.apis import Poi
            poi_search = Poi()
            start_coord = poi_search.search(city, start)
            end_coord = poi_search.search(city, end)
            
            if isinstance(start_coord, tuple) and isinstance(end_coord, tuple):
                from geopy.distance import geodesic
                distance = geodesic(start_coord, end_coord).kilometers
                
                # 修复：根据距离和约束选择交通模式
                if distance <= 1.0:
                    # 1公里以内：步行（如果允许）
                    preferred_mode = "walk" if "walk" not in forbidden_modes else None
                elif 1.5 <= distance <= 20.0:
                    # 1.5-20公里：优先地铁（如果允许）
                    preferred_mode = "metro" if "metro" not in forbidden_modes else None
                else:
                    # 20公里以上：出租车（如果允许）
                    preferred_mode = "taxi" if "taxi" not in forbidden_modes else None
                
                # 如果首选模式被禁止，根据距离寻找替代方案
                if preferred_mode is None:
                    if distance < 1.5:
                        # 距离太近无法用metro，但walk被禁止
                        # 尝试taxi
                        if "taxi" not in forbidden_modes:
                            preferred_mode = "taxi"
                    elif distance <= 20.0:
                        # 中等距离，metro被禁止
                        # 尝试walk或taxi
                        if distance <= 2.0 and "walk" not in forbidden_modes:
                            preferred_mode = "walk"
                        elif "taxi" not in forbidden_modes:
                            preferred_mode = "taxi"
                    # 如果仍然没有可用模式，preferred_mode保持None
                    
                if preferred_mode:
                    print(f"         📏 距离: {distance:.2f}km，选择模式: {preferred_mode}")
                else:
                    print(f"         距离: {distance:.2f}km，无可用的交通方式（所有适用模式都被禁止）")
                    return []
                
                # 关键修复：如果距离超过30公里，拒绝生成交通路径，应该选择更近的POI
                if distance > 30.0:
                    print(f"         距离过长({distance:.2f}km)，拒绝生成交通路径")
                    print(f"         💡 建议：应该选择距离{start}更近的{end}替代方案")
                    return []
            else:
                # 无法获取坐标，默认使用地铁（如果允许）
                if "metro" not in forbidden_modes:
                    preferred_mode = "metro"
                    print(f"         无法获取坐标，默认使用地铁")
                else:
                    print(f"         无法获取坐标且地铁被禁止")
                    return []
            
            # 按优先级尝试不同交通模式，直到获得合理结果（只尝试允许的模式）
            transport_modes = [preferred_mode] if preferred_mode else []
            
            # 添加备选模式（只添加未被禁止的）
            for mode in ["metro", "walk", "taxi"]:
                if mode != preferred_mode and mode not in forbidden_modes and mode not in transport_modes:
                    transport_modes.append(mode)
            
            for mode in transport_modes:
                try:
                    print(f"         🚌 尝试交通模式: {mode}")
                    transports = transportation.goto(
                        city=city, 
                        start=start, 
                        end=end, 
                        start_time=start_time, 
                        transport_type=mode, 
                        verbose=False
                    )
                    
                    # 修复：检查Transportation API的返回结果类型
                    # API可能返回字符串错误信息如"No solution"
                    if isinstance(transports, str):
                        print(f"         {mode}模式返回错误信息: {transports}")
                        # 关键修复：如果metro模式返回"No solution"，说明两地使用相同地铁站
                        # 需要根据实际距离和约束智能选择交通方式
                        if mode == "metro" and transports == "No solution":
                            print(f"         🚇 metro模式返回No solution，两地使用相同地铁站")
                            
                            # 计算两地实际距离
                            try:
                                from chinatravel.environment.tools.poi.apis import Poi
                                poi_search = Poi()
                                start_coord = poi_search.search(city, start)
                                end_coord = poi_search.search(city, end)
                                
                                if isinstance(start_coord, tuple) and isinstance(end_coord, tuple):
                                    from geopy.distance import geodesic
                                    actual_distance = geodesic(start_coord, end_coord).kilometers
                                    print(f"         📏 实际距离: {actual_distance:.2f}km")
                                    
                                    # 根据距离和约束智能选择交通方式
                                    fallback_mode = None
                                    if actual_distance <= 2.0:
                                        # 2km以内：步行（如果允许）
                                        if "walk" not in forbidden_modes:
                                            fallback_mode = "walk"
                                            print(f"         🚶 距离较近，使用步行模式")
                                        elif "taxi" not in forbidden_modes:
                                            fallback_mode = "taxi"
                                            print(f"         🚕 步行被禁止，使用出租车模式")
                                    else:
                                        # 2km以上：使用出租车（如果允许）
                                        if "taxi" not in forbidden_modes:
                                            fallback_mode = "taxi"
                                            print(f"         🚕 距离较远，使用出租车模式")
                                        elif "walk" not in forbidden_modes:
                                            fallback_mode = "walk"
                                            print(f"         🚶 出租车被禁止，使用步行模式（距离较远）")
                                    
                                    if fallback_mode is None:
                                        print(f"         无可用的fallback交通方式（walk和taxi都被禁止）")
                                        continue
                                    
                                    # 调用相应的交通模式
                                    fallback_transports = transportation.goto(
                                        city=city, 
                                        start=start, 
                                        end=end, 
                                        start_time=start_time, 
                                        transport_type=fallback_mode, 
                                        verbose=False
                                    )
                                    
                                    if isinstance(fallback_transports, list) and len(fallback_transports) > 0:
                                        formatted_transports = self._format_transport_response_v2(fallback_transports, people_num, fallback_mode)
                                        print(f"         {fallback_mode}模式成功: {start} -> {end}")
                                        return formatted_transports
                                    else:
                                        print(f"         {fallback_mode}模式也失败")
                                else:
                                    print(f"         无法获取坐标信息")
                            except Exception as fallback_e:
                                print(f"         智能交通选择异常: {fallback_e}")
                        continue
                    
                    # 验证返回结果
                    if isinstance(transports, list) and len(transports) > 0:
                        # 关键修复：不要过滤跨天时间，让Transportation API的时间保持原样
                        # 只验证交通合理性，不修改API返回的时间
                        if self._validate_transport_reasonableness(transports, mode):
                            # 成功获取API数据，调整格式但保持原始时间
                            formatted_transports = self._format_transport_response_v2(transports, people_num, mode)
                            print(f"         Transportation API成功: {start} -> {end} (模式: {mode})")
                            
                            # ：验证格式化后的时间是否合理
                            if self._validate_formatted_transport_times(formatted_transports):
                                return formatted_transports
                            else:
                                print(f"         格式化后时间不合理，尝试下一种模式")
                                continue
                        else:
                            print(f"         {mode}模式不合理，尝试下一种模式")
                            continue
                    
                except Exception as e:
                    print(f"         {mode}模式失败: {e}，尝试下一种模式")
                    continue
            
            # 所有模式都失败，返回空路径
            print(f"         所有交通模式都失败: {start} -> {end}")
            print(f"         尝试的模式: {transport_modes}")
            return []
                
        except Exception as e:
            print(f"         Transportation API异常: {e}，返回空路径")
            import traceback
            traceback.print_exc()
            return []
    
    def _has_cross_day_time(self, time_str: str) -> bool:
        """检查时间是否跨天（超过24小时）"""
        try:
            hour, minute = map(int, time_str.split(":"))
            return hour >= 24
        except:
            return False
    
    def _is_overnight_transport(self, start_time: str, end_time: str) -> bool:
        """检查是否是合理的隔夜交通"""
        try:
            start_hour = int(start_time.split(":")[0])
            end_hour = int(end_time.split(":")[0])
            
            # 如果开始时间在晚上，结束时间在早上，可能是合理的隔夜交通
            if start_hour >= 20 and end_hour <= 10:
                return True
            return False
        except:
            return False
    
    def _check_poi_distance(self, start_poi: str, end_poi: str, max_distance: float = 30.0) -> bool:
        """检查两个POI之间的距离是否合理"""
        try:
            # 先尝试通过推断城市获取坐标
            city = self._infer_city_from_location(start_poi, end_poi)
            
            from chinatravel.environment.tools.poi.apis import Poi
            poi_search = Poi()
            start_coord = poi_search.search(city, start_poi)
            end_coord = poi_search.search(city, end_poi)
            
            if isinstance(start_coord, tuple) and isinstance(end_coord, tuple):
                from geopy.distance import geodesic
                distance = geodesic(start_coord, end_coord).kilometers
                
                if distance > max_distance:
                    print(f"         📏 距离检查失败: {start_poi} → {end_poi} = {distance:.2f}km (超过{max_distance}km)")
                    return False
                else:
                    print(f"         距离检查通过: {distance:.2f}km")
                    return True
            else:
                print(f"         无法获取POI坐标，跳过距离检查")
                return True  # 无法验证时允许通过
                
        except Exception as e:
            print(f"         距离检查异常: {e}")
            return True  # 出错时允许通过
    
    def _validate_formatted_transport_times(self, transports: List[Dict[str, Any]]) -> bool:
        """验证格式化后的交通时间是否合理"""
        try:
            for transport in transports:
                start_time = transport.get("start_time", "")
                end_time = transport.get("end_time", "")
                
                if not start_time or not end_time:
                    continue
                
                # 检查时间格式
                try:
                    start_hour, start_minute = map(int, start_time.split(":"))
                    end_hour, end_minute = map(int, end_time.split(":"))
                except:
                    print(f"         时间格式错误: {start_time} - {end_time}")
                    return False
                
                # 检查时间是否合理（不超过48小时）
                if start_hour > 48 or end_hour > 48:
                    print(f"         时间超出合理范围: {start_time} - {end_time}")
                    return False
                
                # 检查是否是明显的时间错误（结束时间早于开始时间且不是隔夜）
                start_minutes = start_hour * 60 + start_minute
                end_minutes = end_hour * 60 + end_minute
                
                if end_minutes <= start_minutes and not self._is_overnight_transport(start_time, end_time):
                    print(f"         时间逻辑错误: {start_time} >= {end_time}")
                    return False
            
            return True
        except Exception as e:
            print(f"         时间验证异常: {e}")
            return False
    
    def _validate_transport_reasonableness(self, transports: List[Dict], mode: str) -> bool:
        """验证交通路径的合理性"""
        try:
            total_distance = 0
            total_duration = 0
            
            for transport in transports:
                distance = transport.get("distance", 0)
                start_time = transport.get("start_time", "00:00")
                end_time = transport.get("end_time", "00:00")
                transport_mode = transport.get("mode", "")
                
                total_distance += distance
                
                # 计算时间差
                start_minutes = self._time_to_minutes(start_time)
                end_minutes = self._time_to_minutes(end_time)
                duration = end_minutes - start_minutes
                total_duration += duration
                
                # 检查步行距离是否合理
                if transport_mode == "walk" and distance > 5.0:
                    print(f"         步行距离过长: {distance:.2f}km")
                    return False
                
                # 检查时间是否合理
                if duration < 0 or duration > 300:  # 不能超过5小时
                    print(f"         交通时间异常: {duration}分钟")
                    return False
            
            # 整体合理性检查
            if total_distance > 50.0:  # 总距离不能超过50公里
                print(f"         总距离过长: {total_distance:.2f}km")
                return False
                
            if total_duration > 240:  # 总时间不能超过4小时
                print(f"         总时间过长: {total_duration}分钟")
                return False
            
            return True
            
        except Exception as e:
            print(f"         合理性验证异常: {e}")
            return False
    
    def _format_transport_response_v2(self, transports: List, people_num: int, expected_mode: str) -> List[Dict[str, Any]]:
        """格式化Transportation API的响应 - 改进版本，保持与评测工具一致"""
        result = []
        for transport in transports:
            transport_copy = transport.copy()
            mode = transport_copy.get("mode", "")
            distance = transport_copy.get("distance", 0)
            start_time = transport_copy.get("start_time", "00:00")
            end_time = transport_copy.get("end_time", "00:00")
            
            # 关键修复：保持Transportation API的原始时间，不修改API返回的时间
            # 但要确保费用计算正确
            
            if mode == "walk":
                # 关键修复：步行费用格式必须严格匹配评测工具期望
                transport_copy["cost"] = 0.0  # 必须是浮点数
                transport_copy["price"] = 0.0  # 必须是浮点数
                # 步行不需要tickets字段
                if "tickets" in transport_copy:
                    del transport_copy["tickets"]
                    
            elif mode == "metro":
                # 重要修复：使用 Transportation API 返回的真实价格
                api_cost = transport_copy.get("cost", 0)  # API返回的单人地铁费用
                distance = transport_copy.get("distance", 0)
                
                # 关键修复：直接使用API返回的cost作为单人价格
                # Transportation API的cost字段已经是根据距离计算的正确单人价格
                price = round(float(api_cost), 2)
                transport_copy["price"] = price
                
                # tickets = people_num
                transport_copy["tickets"] = people_num
                
                # cost = price × tickets（符合评测工具期望）
                total_cost = round(price * people_num, 2)
                transport_copy["cost"] = total_cost
                
                print(f"         🚇 地铁费用设置: 距离{distance}km, price={price}, tickets={people_num}, cost={total_cost}（API价格×tickets）")
                
            elif mode in ["taxi", "car"]:
                # 出租车：API返回的cost是1辆车的总费用，设置为price，cars=1
                api_cost = transport_copy.get("cost", 0)  # API返回的1辆车总费用
                
                # price = API返回的cost（1辆车的费用）
                price = round(float(api_cost), 2)
                transport_copy["price"] = price
                
                # 关键修复：出租车使用cars字段而不是tickets字段
                # 根据人数计算需要的车辆数量：每辆车最多坐4人
                cars = max(1, (people_num + 3) // 4)  # 1-4人用1辆车，5-8人用2辆车
                transport_copy["cars"] = cars  # 出租车使用cars字段
                # 移除tickets字段（如果存在）
                if "tickets" in transport_copy:
                    del transport_copy["tickets"]
                
                # cost = price × cars（多辆车的总费用）
                total_cost = round(price * cars, 2)
                transport_copy["cost"] = total_cost
                
                print(f"         🚕 出租车费用设置: {people_num}人需要{cars}辆车, price={price} × cars={cars} = cost={total_cost}")
            
            # 关键修复：保持Transportation API返回的原始时间，不修改
            # 只在时间明显异常时才进行修复
            try:
                start_minutes = TimeUtils.to_minutes(start_time)
                end_minutes = TimeUtils.to_minutes(end_time)
                
                # 只在时间明显异常时才修复（如结束时间早于开始时间，或持续时间超过合理范围）
                if end_minutes <= start_minutes and not self._is_overnight_transport(start_time, end_time):
                                    # 使用新工具类的精确时间计算方法
                                    if mode == "walk":
                                        duration = CostCalculator.calculate_walk_duration(distance)
                                        new_end_time = TimeUtils.add_hours(start_time, duration)
                                        transport_copy["end_time"] = new_end_time
                                        print(f"         修复步行时间: {start_time} → {new_end_time} (距离: {distance}km)")
                                    elif mode == "metro":
                                        # 地铁使用30km/h速度
                                        duration = CostCalculator.calculate_metro_duration(distance)
                                        new_end_time = TimeUtils.add_hours(start_time, duration)
                                        transport_copy["end_time"] = new_end_time
                                        print(f"         修复地铁时间: {start_time} → {new_end_time} (距离: {distance}km)")
                                    elif mode in ["taxi", "car"]:
                                        # 出租车使用40km/h速度
                                        duration = CostCalculator.calculate_taxi_duration(distance)
                                        new_end_time = TimeUtils.add_hours(start_time, duration)
                                        transport_copy["end_time"] = new_end_time
                                        print(f"         修复出租车时间: {start_time} → {new_end_time} (距离: {distance}km)")
                                    else:
                                        # 其他模式使用默认15分钟
                                        new_end_time = TimeUtils.add_minutes(start_time, 15)
                                        transport_copy["end_time"] = new_end_time
                                        print(f"         修复其他交通时间: {start_time} → {new_end_time}")
                else:
                    # 保持Transportation API的原始时间
                    transport_copy["start_time"] = start_time
                    transport_copy["end_time"] = end_time
            except:
                pass
            
            result.append(transport_copy)
        
        return result
    
    # 🗑️ 已删除：使用工具类替代
    # - _calculate_metro_price() → CostCalculator.calculate_metro_price()
    # - _calculate_taxi_price() → CostCalculator.calculate_taxi_price()
    # - _calculate_walk_time() → TimeUtils.add_hours(start_time, CostCalculator.calculate_walk_duration(distance))
    # - _add_time_hours() → TimeUtils.add_hours()
    # - _time_to_minutes() → TimeUtils.to_minutes()
    # - _add_buffer_time() → TimeUtils.add_minutes()
    
    def _infer_city_from_location(self, start: str, end: str) -> str:
        """从POI数据库中查找地点所属城市"""
        from chinatravel.environment.tools.poi.apis import Poi
        
        try:
            poi_search = Poi()
            locations = [start, end]
            
            # 支持的城市列表
            cities = ["北京", "上海", "南京", "苏州", "杭州", "深圳", "成都", "武汉", "广州", "重庆"]
            
            # 遍历所有地点，在每个城市中查找
            for location in locations:
                for city in cities:
                    result = poi_search.search(city, location)
                    if not isinstance(result, str):  # 找到了坐标元组，说明该地点在此城市
                        print(f"         从POI数据库确定: '{location}' 位于 {city}")
                        return city
            
            # 如果都没找到，默认返回上海
            print(f"         在POI数据库中未找到 '{start}' 或 '{end}'，默认使用上海")
            return "上海"
            
        except Exception as e:
            print(f"         城市推断失败: {e}，默认使用上海")
            return "上海"
    
    
    def _convert_plan_to_json(self, day: int, planned_activities: List[Dict[str, Any]], people_num: int) -> Dict[str, Any]:
        """将规划转换为JSON格式"""
        return {
            "day": day,
            "activities": planned_activities
        }
    
    
    
    
    def _format_transport_response(self, transports: List, people_num: int) -> List[Dict[str, Any]]:
        """格式化Transportation API的响应 - 验证合理性并修复异常"""
        # 使用新的格式化方法，保持兼容性
        return self._format_transport_response_v2(transports, people_num, "")
    
    

    def _get_filtered_attractions(self, city: str, constraints: Dict[str, Any], max_items: int = 100) -> List[Dict[str, Any]]:
        """获取过滤后的景点信息 - 优先搜索用户要求的景点，大幅增加数据量"""
        try:
            # 使用新字段名（名称和类型分离）
            required_attraction_names = constraints.get("required_attraction_names", [])
            required_attraction_types = constraints.get("required_attraction_types", [])
            
            prohibited_attraction_names = constraints.get("forbidden_attraction_names", [])
            prohibited_attraction_types = constraints.get("forbidden_attraction_types", [])
            prohibited_attractions = prohibited_attraction_names + prohibited_attraction_types  # 合并
            
            free_attractions_only = constraints.get("free_attractions_only", False)  # 免费景点约束
            attraction_budget = constraints.get("attraction_budget", {})  # 景点预算约束
            
            filtered = []
            seen_names = set()
            
            if free_attractions_only:
                print(f"   应用免费景点约束：只选择门票价格为0的景点")
            
            if attraction_budget and attraction_budget.get("total"):
                print(f"   应用景点预算约束：总预算{attraction_budget.get('total')}元")
            
            # 第一步A：专门搜索用户要求的景点名称
            if required_attraction_names:
                print(f"   优先搜索用户要求的景点名称: {required_attraction_names}")
                for required_name in required_attraction_names:
                    # 使用景点名称直接搜索，增加搜索量
                    required_results = self.rag_retriever.search_attractions(required_name, city, top_k=200)
                    print(f"      RAG搜索'{required_name}'返回{len(required_results)}个结果")
                    
                    # 调试：打印前5个搜索结果
                    if len(required_results) > 0:
                        print(f"         前5个结果: {[r.get('name', '') for r in required_results[:5]]}")
                    
                    # 精确匹配和模糊匹配
                    exact_matches = []
                    fuzzy_matches = []
                    
                    for attraction in required_results:
                        attraction_name = attraction.get("name", "")
                        attraction_type = attraction.get("type", "")
                        price = float(attraction.get("price", 0))
                        
                        # 应用免费景点约束
                        if free_attractions_only and price > 0:
                            print(f"      跳过收费的用户要求景点: {attraction_name} (价格: {price}元)")
                            continue  # 跳过收费景点
                        
                        # 关键修复：检查景点类型是否被禁止
                        if not self._is_attraction_type_allowed(attraction_type, constraints):
                            print(f"      🚫 跳过禁止类型的用户要求景点: {attraction_name} (类型: {attraction_type})")
                            continue
                        
                        if attraction_name not in seen_names and not any(prohibited in attraction_name for prohibited in prohibited_attractions):
                            # 精确匹配（完全相等）
                            if attraction_name == required_name:
                                exact_matches.append(attraction)
                                print(f"      精确匹配用户要求的景点: {attraction_name} (价格: {price}元)")
                            # 模糊匹配（包含关系）
                            elif required_name in attraction_name or attraction_name in required_name:
                                fuzzy_matches.append(attraction)
                                print(f"      模糊匹配用户要求的景点: {attraction_name} (价格: {price}元，要求: {required_name})")
                    
                    # 优先使用精确匹配，然后是模糊匹配
                    for attraction in exact_matches + fuzzy_matches:
                        attraction_name = attraction.get("name", "")
                        if attraction_name not in seen_names:
                            filtered.append(attraction)
                            seen_names.add(attraction_name)
            
            # 第一步B：专门搜索用户要求的景点类型
            if required_attraction_types:
                print(f"   优先搜索用户要求的景点类型: {required_attraction_types}")
                for required_type in required_attraction_types:
                    # 使用类型关键词搜索，获取更多相关景点
                    type_results = self.rag_retriever.search_attractions(f"{city}{required_type}", city, top_k=200)
                    print(f"      RAG搜索'{required_type}'返回{len(type_results)}个结果")
                    
                    # 调试：打印前5个搜索结果
                    if len(type_results) > 0:
                        result_names = [r.get('name', '') + '(' + r.get('type', '') + ')' for r in type_results[:5]]
                        print(f"         前5个结果: {result_names}")
                    
                    type_matches = []
                    for attraction in type_results:
                        attraction_name = attraction.get("name", "")
                        attraction_type = attraction.get("type", "")
                        price = float(attraction.get("price", 0))
                        
                        # 关键：检查景点类型是否匹配
                        if attraction_type != required_type:
                            continue  # 类型不匹配，跳过
                        
                        # 应用免费景点约束
                        if free_attractions_only and price > 0:
                            continue
                        
                        # 检查景点类型是否被禁止
                        if not self._is_attraction_type_allowed(attraction_type, constraints):
                            continue
                        
                        if attraction_name not in seen_names and not any(prohibited in attraction_name for prohibited in prohibited_attractions):
                            type_matches.append(attraction)
                            print(f"      类型匹配用户要求的景点: {attraction_name} (类型: {attraction_type}, 价格: {price}元)")
                    
                    # 添加类型匹配的景点
                    for attraction in type_matches:
                        attraction_name = attraction.get("name", "")
                        if attraction_name not in seen_names:
                            filtered.append(attraction)
                            seen_names.add(attraction_name)
            
            # 第二步：大量多策略搜索补充景点，确保足够不重复选择
            search_queries = [
                f"{city}热门景点推荐",
                f"{city}旅游景点",
                f"{city}必去景点",
                f"{city}网红打卡地",
                f"{city}历史文化景点",
                f"{city}免费景点",
                f"{city}公园广场",
                f"{city}博物馆",
                f"{city}古迹景点",
                f"{city}自然风光"
            ]
            
            general_attractions = []
            for query in search_queries:
                query_results = self.rag_retriever.search_attractions(query, city, top_k=max_items * 2)  # 每个查询获取更多结果
                general_attractions.extend(query_results)
            
            # 去重并保留前面的结果
            unique_attractions = []
            seen_ids = set()
            for attraction in general_attractions:
                attraction_id = attraction.get("id", attraction.get("name", ""))
                if attraction_id not in seen_ids:
                    unique_attractions.append(attraction)
                    seen_ids.add(attraction_id)
            
            general_attractions = unique_attractions[:max_items * 8]  # 大幅增加景点池，确保足够不重复选择
            
            for attraction in general_attractions:
                attraction_name = attraction.get("name", "")
                attraction_type = attraction.get("type", "")
                
                # 过滤禁止的景点类型和重复的景点，并应用免费景点约束
                price = float(attraction.get("price", 0))
                
                # 应用免费景点约束
                if free_attractions_only and price > 0:
                    continue  # 跳过收费景点
                
                # 关键修复：先检查景点类型是否被允许（避免禁止类型进入候选池）
                if not self._is_attraction_type_allowed(attraction_type, constraints):
                    print(f"   🚫 跳过禁止类型的景点: {attraction_name} (类型: {attraction_type})")
                    continue
                
                if (not any(prohibited in attraction_name for prohibited in prohibited_attractions) and
                    attraction_name not in seen_names and attraction_name):
                    
                    filtered.append(attraction)
                    seen_names.add(attraction_name)
                    
                    # 如果是免费景点约束，记录一下
                    if free_attractions_only:
                        print(f"   选择免费景点: {attraction_name} (价格: {price}元)")
                    
                if len(filtered) >= max_items:
                    break
            
            # 修复：正确计算用户要求的景点数量（包括名称匹配和类型匹配）
            required_count = 0
            for attr in filtered:
                attr_name = attr.get("name", "")
                attr_type = attr.get("type", "")
                # 检查是否匹配要求的名称
                if any(req in attr_name or attr_name in req for req in required_attraction_names):
                    required_count += 1
                    continue
                # 检查是否匹配要求的类型
                if attr_type in required_attraction_types:
                    required_count += 1
            
            print(f"   🏛️ 获取了 {len(filtered)} 个景点选项 (包含 {required_count} 个用户要求的景点)")
            return filtered
        except Exception as e:
            print(f"获取景点信息失败: {e}")
            return []

    def _is_attraction_type_allowed(self, attraction_type: str, constraints: Dict[str, Any]) -> bool:
        """检查景点类型是否被允许"""
        try:
            # 优先检查新字段 forbidden_attraction_types
            forbidden_types = constraints.get("forbidden_attraction_types", [])
            
            # 检查是否在禁止类型列表中
            for forbidden in forbidden_types:
                if forbidden in attraction_type or attraction_type == forbidden:
                    return False
            
            # 兼容：也检查旧字段 forbidden_attractions 中的景点类型
            forbidden_attractions = constraints.get("forbidden_attractions", [])
            
            # 定义所有可能的景点类型
            valid_attraction_types = [
                "博物馆/纪念馆", "美术馆/艺术馆", "红色景点", "自然风光", "人文景观",
                "大学校园", "历史古迹", "游乐园/体育娱乐", "图书馆", "园林",
                "其它", "文化旅游区", "公园", "商业街区"
            ]
            
            # 检查 forbidden_attractions 中是否包含景点类型
            for forbidden in forbidden_attractions:
                if forbidden in valid_attraction_types:
                    # 这是一个景点类型约束
                    if forbidden in attraction_type or attraction_type == forbidden:
                        return False
            
            # 兼容旧的 hard_constraints 检查方式
            hard_constraints = constraints.get("hard_constraints", [])
            
            for constraint in hard_constraints:
                if isinstance(constraint, str) and "attraction_type_set" in constraint:
                    # 解析约束中的禁止类型
                    if "自然风光" in constraint and "自然风光" in attraction_type:
                        return False
                    if "游乐园/体育娱乐" in constraint and ("游乐园" in attraction_type or "体育娱乐" in attraction_type):
                        return False
                    if "大学校园" in constraint and "大学校园" in attraction_type:
                        return False
                    if "商业街区" in constraint and "商业街区" in attraction_type:
                        return False
            
            return True
        except Exception as e:
            print(f"景点类型检查异常: {e}")
            return True
    
    def _get_filtered_restaurants(self, city: str, constraints: Dict[str, Any], max_items: int = 50, days: int = 3, people_number: int = 2) -> List[Dict[str, Any]]:
        """获取过滤后的餐厅信息 - 优先搜索用户要求的餐厅，应用预算约束
        
        Args:
            city: 城市名称
            constraints: 约束条件
            max_items: 最大返回数量
            days: 旅行天数，用于估算餐数
            people_number: 人数，用于计算总费用
        """
        try:
            required_restaurants = constraints.get("required_restaurants", [])
            prohibited_restaurants = constraints.get("prohibited_restaurants", []) + constraints.get("forbidden_restaurants", [])
            required_restaurant_types = constraints.get("required_restaurant_types", [])  # 必须餐厅类型
            forbidden_restaurant_types = constraints.get("forbidden_restaurant_types", [])  # 禁止餐厅类型
            restaurant_budget = constraints.get("restaurant_budget", {})  # 餐厅预算约束
            
            all_restaurants = []
            
            # 第一步：优先搜索用户要求的餐厅
            if required_restaurants:
                print(f"   优先搜索用户要求的餐厅: {required_restaurants}")
                for required_name in required_restaurants:
                    print(f"      搜索餐厅: {required_name}")
                    
                    # 多策略搜索确保找到用户要求的餐厅
                    search_strategies = [
                        required_name,  # 完整名称
                        required_name.split('·')[0] if '·' in required_name else required_name,  # 主要部分
                        required_name.split('(')[0] if '(' in required_name else required_name,  # 去掉括号
                        f"{city} {required_name}",  # 加上城市名
                    ]
                    
                    found_restaurant = False
                    for search_term in search_strategies:
                        if found_restaurant:
                            break
                            
                        print(f"        尝试搜索词: {search_term}")
                        required_results = self.rag_retriever.search_restaurants(search_term, city, top_k=100)  # 大幅增加搜索数量
                        
                        # 精确匹配和模糊匹配
                        for restaurant in required_results:
                            restaurant_name = restaurant.get("name", "")
                            
                            # 更宽松的匹配策略
                            is_match = (
                                restaurant_name == required_name or 
                                required_name in restaurant_name or 
                                restaurant_name in required_name or
                                # 处理餐厅名称的变体
                                (required_name.replace('·', '') in restaurant_name.replace('·', '')) or
                                (required_name.replace('(', '').replace(')', '') in restaurant_name.replace('(', '').replace(')', ''))
                            )
                            
                            if is_match:
                                all_restaurants.append(restaurant)
                                print(f"      找到用户要求的餐厅: {restaurant_name} (匹配: {required_name})")
                                found_restaurant = True
                                break
                    
                    if not found_restaurant:
                        print(f"      未找到用户要求的餐厅: {required_name}")
            
            # 第1.5步：搜索用户要求的餐厅类型
            if required_restaurant_types:
                print(f"   🥘 优先搜索用户要求的餐厅类型: {required_restaurant_types}")
                for required_type in required_restaurant_types:
                    print(f"      搜索{required_type}餐厅")
                    
                    # 构建类型相关的搜索词
                    type_search_queries = [
                        f"{city} {required_type}",
                        f"{city} {required_type}餐厅",
                        f"{city} {required_type}菜",
                        f"{required_type}",
                        f"{required_type}餐厅"
                    ]
                    
                    found_type_restaurants = []
                    for search_term in type_search_queries:
                        print(f"        尝试搜索词: {search_term}")
                        type_results = self.rag_retriever.search_restaurants(search_term, city, top_k=50)
                        
                        for restaurant in type_results:
                            cuisine_type = restaurant.get("cuisine", "")
                            restaurant_name = restaurant.get("name", "")
                            
                            # 检查餐厅类型是否匹配
                            if required_type in cuisine_type or cuisine_type in required_type:
                                all_restaurants.append(restaurant)
                                found_type_restaurants.append(restaurant_name)
                                print(f"      找到{required_type}餐厅: {restaurant_name} (类型: {cuisine_type})")
                    
                    if found_type_restaurants:
                        print(f"      找到 {len(found_type_restaurants)} 个{required_type}餐厅")
                    else:
                        print(f"      未找到{required_type}餐厅")
            
            # 第二步：多策略搜索补充餐厅
            search_queries = [
                f"{city}推荐餐厅美食",
                f"{city}特色小吃",
                f"{city}网红餐厅",
                f"{city}老字号餐厅",
                f"{city}24小时餐厅",
                f"{city}早餐店",
                f"{city}夜宵"
            ]
            
            for query in search_queries:
                query_results = self.rag_retriever.search_restaurants(query, city, top_k=max_items * 3)  # 增加一般搜索数量
                all_restaurants.extend(query_results)
            
            # 去重
            unique_restaurants = []
            seen_ids = set()
            for restaurant in all_restaurants:
                restaurant_id = restaurant.get("id", restaurant.get("name", ""))
                if restaurant_id not in seen_ids:
                    unique_restaurants.append(restaurant)
                    seen_ids.add(restaurant_id)
            
            restaurants = unique_restaurants[:max_items * 10]  # 进一步增加餐厅池大小
            
            # 第三步：优先级过滤 - 用户要求的餐厅优先
            priority_restaurants = []  # 用户要求的餐厅
            other_restaurants = []     # 其他餐厅
            seen_names = set()
            
            for restaurant in restaurants:
                restaurant_name = restaurant.get("name", "")
                cuisine_type = restaurant.get("cuisine", "")
                
                # 跳过禁止的餐厅和重复的餐厅
                if (any(prohibited in restaurant_name for prohibited in prohibited_restaurants) or
                    restaurant_name in seen_names or not restaurant_name):
                    continue
                
                # ：跳过禁止的餐厅类型
                if forbidden_restaurant_types and cuisine_type:
                    if any(forbidden_type in cuisine_type or cuisine_type in forbidden_type 
                           for forbidden_type in forbidden_restaurant_types):
                        print(f"      🚫 跳过禁止类型的餐厅: {restaurant_name} (类型: {cuisine_type})")
                        continue
                
                # 验证餐厅有有效的开放时间
                open_time = restaurant.get("opentime", "")
                close_time = restaurant.get("endtime", "")
                if not (open_time and close_time):
                    continue
                
                # ：应用餐厅预算约束
                # 注意：数据库中的price是人均价格
                restaurant_price_per_person = float(restaurant.get("price", 0))
                
                if restaurant_budget:
                    total_budget = restaurant_budget.get("total")
                    per_meal_budget = restaurant_budget.get("per_meal")
                    
                    # 关键修复：per_meal_budget是所有人的总预算，restaurant_price是单人价格
                    # 检查每餐预算约束
                    total_meal_cost = restaurant_price_per_person * people_number
                    if per_meal_budget and total_meal_cost > per_meal_budget:
                        print(f"      跳过超出每餐预算的餐厅: {restaurant_name} (总费用: {total_meal_cost:.0f}元={restaurant_price_per_person}×{people_number}人, 预算: {per_meal_budget:.0f}元)")
                        continue
                    
                    # 关键：估算总餐厅费用是否会超预算
                    # 如果有总预算约束，需要考虑这个餐厅是否会导致超预算
                    if total_budget:
                        # 动态估算：根据实际天数计算餐数
                        # 2天:3餐, 3天:5餐, 4天:7餐 (公式: (days-1)*2+1)
                        estimated_meals = max(1, (days - 1) * 2 + 1)  # 至少1餐
                        estimated_total_cost = total_meal_cost * estimated_meals
                        if estimated_total_cost > total_budget:
                            print(f"      跳过可能导致总预算超支的餐厅: {restaurant_name} (单价: {restaurant_price_per_person}元/人, 估算{days}天{estimated_meals}餐×{people_number}人={estimated_total_cost:.0f}元, 预算: {total_budget:.0f}元)")
                            continue
                
                # 检查是否是用户要求的餐厅
                is_required = any(
                    restaurant_name == required or required in restaurant_name or restaurant_name in required
                    for required in required_restaurants
                )
                
                # ：检查是否是用户要求的餐厅类型
                is_required_type = False
                if required_restaurant_types and cuisine_type:
                    is_required_type = any(
                        required_type in cuisine_type or cuisine_type in required_type
                        for required_type in required_restaurant_types
                    )
                
                if is_required or is_required_type:
                    priority_restaurants.append(restaurant)
                    if is_required:
                        print(f"      优先选择用户要求的餐厅: {restaurant_name}")
                    if is_required_type:
                        print(f"      🥘 优先选择用户要求类型的餐厅: {restaurant_name} (类型: {cuisine_type})")
                else:
                    # 如果有餐厅类型要求，只有在没有足够优先餐厅时才添加其他餐厅
                    if not required_restaurant_types or len(priority_restaurants) < max_items // 2:
                        other_restaurants.append(restaurant)
                
                seen_names.add(restaurant_name)
            
            # 合并：用户要求的餐厅在前，其他餐厅在后
            filtered = priority_restaurants + other_restaurants
            filtered = filtered[:max_items]
            
            print(f"   🍽️ 获取了 {len(filtered)} 个不重复的餐厅选项")
            return filtered
        except Exception as e:
            print(f"获取餐厅信息失败: {e}")
            return []
    
    def _get_filtered_accommodations(self, city: str, people_num: int, constraints: Dict[str, Any], max_items: int = 5, days: int = 3) -> List[Dict[str, Any]]:
        """获取过滤后的住宿信息 - 支持特征过滤和预算限制"""
        try:
            required_hotels = constraints.get("required_hotels", [])
            forbidden_hotels = constraints.get("forbidden_hotels", [])
            # 关键修复：使用副本避免修改原始约束
            required_hotel_features = constraints.get("required_hotel_features", []).copy() if constraints.get("required_hotel_features") else []
            forbidden_hotel_features = constraints.get("forbidden_hotel_features", [])
            accommodation_budget = constraints.get("accommodation_budget", {})
            
            # ：特殊处理"单床房"/"双床房"这类词汇（它们是numbed字段，不是特征）
            required_numbed = None  # None表示无要求
            if required_hotel_features:
                features_to_remove = []
                for feature in required_hotel_features:
                    if "单床" in feature or feature in ["单床房", "单人房", "单人间"]:
                        required_numbed = 1
                        features_to_remove.append(feature)
                        print(f"   检测到单床房要求，将过滤 numbed=1 的酒店")
                    elif "双床" in feature or feature in ["双床房", "双人房", "双人间", "标准间"]:
                        required_numbed = 2
                        features_to_remove.append(feature)
                        print(f"   检测到双床房要求，将过滤 numbed=2 的酒店")
                
                # 从特征列表中移除床位相关的"特征"
                for feature in features_to_remove:
                    required_hotel_features.remove(feature)
                
                print(f"   处理后的特征列表: {required_hotel_features}")
            
            all_accommodations = []
            seen_names = set()
            
            # 第一步：专门搜索用户要求的酒店
            if required_hotels:
                print(f"   优先搜索用户要求的酒店: {required_hotels}")
                for required_hotel in required_hotels:
                    print(f"      搜索酒店: {required_hotel}")
                    
                    # 多策略搜索确保找到用户要求的酒店
                    search_strategies = [
                        required_hotel,  # 完整名称
                        required_hotel.split('(')[0] if '(' in required_hotel else required_hotel,  # 去掉括号部分
                        f"{city} {required_hotel}",  # 加上城市名
                        f"{required_hotel} 酒店",  # 加上酒店关键词
                        # 提取关键词搜索
                        required_hotel.replace('酒店', '').replace('公寓', '').replace('(', ' ').replace(')', ' ').strip()
                    ]
                    
                    found_hotel = False
                    for search_term in search_strategies:
                        if found_hotel:
                            break
                            
                        print(f"        尝试搜索词: {search_term}")
                        required_results = self.rag_retriever.search_accommodations(search_term, city, top_k=50)  # 大幅增加搜索数量
                        
                        # 精确匹配和模糊匹配
                        for accommodation in required_results:
                            hotel_name = accommodation.get("name", "")
                            
                            # 更宽松的匹配策略
                            is_match = (
                                hotel_name == required_hotel or 
                                required_hotel in hotel_name or 
                                hotel_name in required_hotel or
                                # 处理酒店名称的变体
                                self._hotel_name_similarity(required_hotel, hotel_name)
                            )
                            
                            if is_match and hotel_name not in seen_names:
                                all_accommodations.append(accommodation)
                                seen_names.add(hotel_name)
                                print(f"      找到用户要求的酒店: {hotel_name} (匹配: {required_hotel})")
                                found_hotel = True
                                break
                    
                    if not found_hotel:
                        print(f"      未找到用户要求的酒店: {required_hotel}")
            
            # 第1.5步：专门搜索用户要求特征的酒店 + 直接数据库查询
            if required_hotel_features or required_numbed is not None:
                if required_hotel_features:
                    print(f"   专门搜索有特定特征的酒店: {required_hotel_features}")
                if required_numbed is not None:
                    print(f"   床位要求: numbed={required_numbed}")
                
                # ：直接从数据库API查询特定特征的酒店
                try:
                    from chinatravel.environment.tools.accommodations.apis import Accommodations
                    accommodations_api = Accommodations()
                    
                    if city in accommodations_api.data:
                        city_data = accommodations_api.data[city]
                        print(f"        直接查询数据库：{city}有{len(city_data)}个酒店")
                        
                        # 先应用床位约束
                        if required_numbed is not None:
                            city_data = city_data[city_data['numbed'] == required_numbed]
                            print(f"        床位过滤后: {len(city_data)}个酒店 (numbed={required_numbed})")
                            
                            # 如果只有床位约束没有特征约束，直接添加所有符合床位的酒店
                            if not required_hotel_features:
                                print(f"        仅床位约束，添加所有符合床位的酒店")
                                for _, hotel_row in city_data.iterrows():
                                    hotel_info = {
                                        'id': hotel_row['id'],
                                        'name': hotel_row['name'],
                                        'city': city,
                                        'lat': hotel_row['lat'],
                                        'lon': hotel_row['lon'],
                                        'price': hotel_row['price'],
                                        'numbed': hotel_row['numbed'],
                                        'featurehoteltype': hotel_row['featurehoteltype'],
                                        'score': 1.0  # 直接查询的结果给高分
                                    }
                                    
                                    hotel_name = hotel_info["name"]
                                    if hotel_name not in seen_names:
                                        all_accommodations.append(hotel_info)
                                        seen_names.add(hotel_name)
                                        if len(all_accommodations) <= 10:  # 只打印前10个
                                            print(f"      数据库找到单床房酒店: {hotel_name} (价格: {hotel_row['price']})")
                        
                        for required_feature in required_hotel_features:
                            # 直接在数据库中查找包含特定特征的酒店
                            feature_hotels = city_data[city_data['featurehoteltype'].str.contains(required_feature, na=False)]
                            print(f"        数据库中有{required_feature}特征的酒店: {len(feature_hotels)}个")
                            
                            for _, hotel_row in feature_hotels.iterrows():
                                hotel_info = {
                                    'id': hotel_row['id'],
                                    'name': hotel_row['name'],
                                    'city': city,
                                    'lat': hotel_row['lat'],
                                    'lon': hotel_row['lon'],
                                    'price': hotel_row['price'],
                                    'numbed': hotel_row['numbed'],
                                    'featurehoteltype': hotel_row['featurehoteltype'],
                                    'score': 1.0  # 直接查询的结果给高分
                                }
                                
                                hotel_name = hotel_info["name"]
                                if hotel_name not in seen_names:
                                    all_accommodations.append(hotel_info)
                                    seen_names.add(hotel_name)
                                    print(f"      数据库直接找到{required_feature}特征酒店: {hotel_name} (特征: {hotel_row['featurehoteltype']}, 价格: {hotel_row['price']})")
                except Exception as e:
                    print(f"        直接数据库查询失败: {e}")
                
                # 继续原有的RAG搜索作为补充
                for required_feature in required_hotel_features:
                    feature_search_queries = [
                        f"{city} {required_feature} 酒店",
                        f"{city} {required_feature}",
                        f"{required_feature} 酒店 {city}",
                        f"{city}酒店 {required_feature}",
                        f"{city}住宿 {required_feature}"
                    ]
                    
                    for search_term in feature_search_queries:
                        print(f"        RAG搜索特征酒店: {search_term}")
                        feature_results = self.rag_retriever.search_accommodations(search_term, city, top_k=50)
                        
                        for accommodation in feature_results:
                            hotel_name = accommodation.get("name", "")
                            hotel_feature = accommodation.get("featurehoteltype", "")
                            
                            # 检查特征匹配
                            if (required_feature in hotel_feature or 
                                hotel_feature in required_feature or
                                required_feature.replace(' ', '') in hotel_feature.replace(' ', '')):
                                
                                if hotel_name not in seen_names:
                                    all_accommodations.append(accommodation)
                                    seen_names.add(hotel_name)
                                    print(f"      RAG找到{required_feature}特征酒店: {hotel_name} (特征: {hotel_feature})")
            
            # 第二步：通用搜索补充酒店选项
            general_search_queries = [
                f"{city}酒店住宿推荐",
                f"{city}酒店",
                f"{city}住宿",
                f"{city}精品酒店",
                f"{city}商务酒店",
                f"{city}停车 酒店",  # 新增：专门搜索停车相关
                f"{city}免费停车",   # 新增：专门搜索免费停车
            ]
            
            for query in general_search_queries:
                general_results = self.rag_retriever.search_accommodations(query, city, top_k=50)  # 增加搜索数量
                for accommodation in general_results:
                    hotel_name = accommodation.get("name", "")
                    if hotel_name not in seen_names:
                        all_accommodations.append(accommodation)
                        seen_names.add(hotel_name)
            
            # 第三步：优先级过滤 - 用户要求的酒店优先，应用特征和预算过滤
            priority_hotels = []  # 用户要求的酒店
            other_hotels = []     # 其他酒店
            
            # 修复：提取预算限制，确保accommodation_budget不为None
            total_budget = None
            per_night_budget = None
            if accommodation_budget and isinstance(accommodation_budget, dict):
                total_budget = accommodation_budget.get("total")
                per_night_budget = accommodation_budget.get("per_night")
            else:
                print(f"   住宿预算信息无效: {accommodation_budget}")
                accommodation_budget = {}  # 确保后续代码不会出错
            # 修复：days应该从参数获取而不是硬编码
            
            for hotel in all_accommodations:
                hotel_name = hotel.get("name", "")
                hotel_price = float(hotel.get("price", 0))
                hotel_feature = hotel.get("featurehoteltype", "")
                hotel_numbed = int(hotel.get("numbed", 2))  # 默认双床
                
                # ：检查床位数约束
                if required_numbed is not None and hotel_numbed != required_numbed:
                    print(f"      跳过不符合床位要求的酒店: {hotel_name} (床位: {hotel_numbed}, 要求: {required_numbed})")
                    continue
                
                # 检查是否被禁止
                is_forbidden = any(
                    forbidden_hotel.lower() in hotel_name.lower() or hotel_name.lower() in forbidden_hotel.lower()
                    for forbidden_hotel in forbidden_hotels
                )
                
                if is_forbidden:
                    print(f"      🚫 跳过禁止的酒店: {hotel_name}")
                    continue
                
                # 修复：检查酒店特征约束 - 更宽松的匹配逻辑
                if required_hotel_features:
                    feature_match = False
                    for required_feature in required_hotel_features:
                        # 尝试多种匹配方式
                        if (required_feature in hotel_feature or 
                            hotel_feature in required_feature or
                            required_feature.replace(' ', '') in hotel_feature.replace(' ', '') or
                            hotel_feature.replace(' ', '') in required_feature.replace(' ', '')):
                            feature_match = True
                            print(f"      酒店特征匹配: {hotel_name} (特征: {hotel_feature}, 匹配: {required_feature})")
                            break
                    
                    if not feature_match:
                        #print(f"      跳过不符合特征要求的酒店: {hotel_name} (特征: {hotel_feature}, 要求: {required_hotel_features})")
                        continue
                
                if forbidden_hotel_features:
                    has_forbidden_feature = any(
                        forbidden_feature in hotel_feature for forbidden_feature in forbidden_hotel_features
                    )
                    if has_forbidden_feature:
                        print(f"      🚫 跳过有禁止特征的酒店: {hotel_name} (特征: {hotel_feature})")
                        continue
                
                # ：检查预算约束
                if per_night_budget and hotel_price > per_night_budget:
                    print(f"      跳过超出每晚预算的酒店: {hotel_name} (价格: {hotel_price}, 预算: {per_night_budget})")
                    continue
                
                if total_budget:
                    # 计算所需房间数以估算总费用
                    numbed = int(hotel.get("numbed", 1))
                    if numbed == 1:
                        rooms_needed = people_num
                    else:
                        rooms_needed = max(1, (people_num + numbed - 1) // numbed)
                    
                    # 关键修复：计算单次费用而不是总费用
                    # 原因：可能需要不同价位的酒店来满足预算（第1天贵，后续天便宜）
                    single_night_cost = hotel_price * rooms_needed  # 单晚费用
                    
                    # 只过滤掉明显超预算的酒店（单晚费用>总预算）
                    if single_night_cost > total_budget:
                        print(f"      跳过单晚超预算的酒店: {hotel_name} (单晚费用: {single_night_cost}, 总预算: {total_budget})")
                        continue
                    
                    # 放宽条件：估算总费用>预算时，如果单晚费用合理也保留（作为后续备选）
                    estimated_total_cost = single_night_cost * (days - 1)
                    if estimated_total_cost > total_budget:
                        # 如果单晚费用<预算的50%，保留（可以作为后续便宜选项）
                        if single_night_cost < total_budget * 0.5:
                            print(f"      💡 保留便宜酒店作为备选: {hotel_name} (单晚: {single_night_cost}元)")
                        else:
                            print(f"      跳过超出总预算的酒店: {hotel_name} (估算总费用: {estimated_total_cost}, 预算: {total_budget})")
                            continue
                
                # 检查是否是用户要求的酒店 - 使用增强匹配
                is_required = any(
                    self._hotel_name_similarity(required_hotel, hotel_name)
                    for required_hotel in required_hotels
                )
                
                if is_required:
                    priority_hotels.append(hotel)
                    print(f"      优先选择用户要求的酒店: {hotel_name} (特征: {hotel_feature}, 价格: {hotel_price})")
                else:
                    # 如果有酒店要求，只有在没有足够优先酒店时才添加其他酒店
                    if not required_hotels or len(priority_hotels) < max_items // 2:
                        other_hotels.append(hotel)
                        if required_hotel_features:
                            print(f"      选择符合特征要求的酒店: {hotel_name} (特征: {hotel_feature})")
            
            # 合并：用户要求的酒店在前，其他酒店在后
            filtered = priority_hotels + other_hotels
            filtered = filtered[:max_items]
            
            # 关键修复：如果因为特征要求过滤掉了所有酒店，放宽限制
            if len(filtered) == 0 and (required_hotel_features or required_numbed is not None):
                print(f"   特征/床位要求过严，未找到任何酒店，放宽特征限制重新搜索...")
                
                # 重新搜索，不应用特征限制，但保留床位约束
                backup_hotels = []
                for hotel in all_accommodations:
                    hotel_name = hotel.get("name", "")
                    hotel_price = float(hotel.get("price", 0))
                    hotel_numbed = int(hotel.get("numbed", 2))
                    
                    # 保留床位约束（这是用户明确要求的）
                    if required_numbed is not None and hotel_numbed != required_numbed:
                        continue
                    
                    # 只应用预算约束，忽略特征约束
                    budget_ok = True
                    if per_night_budget and hotel_price > per_night_budget:
                        budget_ok = False
                    
                    if total_budget:
                        numbed = int(hotel.get("numbed", 1))
                        if numbed == 1:
                            rooms_needed = people_num
                        else:
                            rooms_needed = max(1, (people_num + numbed - 1) // numbed)
                        
                        estimated_total_cost = hotel_price * rooms_needed * (days - 1)
                        if estimated_total_cost > total_budget:
                            budget_ok = False
                    
                    if budget_ok:
                        backup_hotels.append(hotel)
                        print(f"      备用酒店: {hotel_name} (床位: {hotel_numbed}, 特征: {hotel.get('featurehoteltype', '')}, 价格: {hotel_price})")
                
                filtered = backup_hotels[:max_items]
                print(f"   备用方案：获取了 {len(filtered)} 个酒店选项（放宽特征限制，保留床位约束）")
            
            print(f"   获取了 {len(filtered)} 个不重复的酒店选项")
            if required_hotels:
                print(f"      📍 其中优先酒店: {len(priority_hotels)} 个")
                if len(priority_hotels) == 0:
                    print(f"      警告：未找到任何用户要求的酒店！请检查酒店名称是否正确")
                    print(f"      搜索的酒店: {required_hotels}")
                    print(f"      可用酒店: {[h.get('name', '') for h in filtered[:10]]}")
            
            if required_numbed is not None and len(filtered) > 0:
                actual_numbed_count = len([h for h in filtered if h.get('numbed') == required_numbed])
                print(f"      符合床位要求的酒店: {actual_numbed_count} 个 (numbed={required_numbed})")
                # 调试：打印前3个酒店的床位
                for i, h in enumerate(filtered[:3]):
                    print(f"         {i+1}. {h.get('name', '?')} (床位:{h.get('numbed', '?')}, 价格:{h.get('price', '?')})")
            
            if required_hotel_features and len(filtered) > 0:
                print(f"      📍 符合特征要求的酒店: {len([h for h in filtered if any(f in h.get('featurehoteltype', '') for f in required_hotel_features)])} 个")
            
            return filtered
            
        except Exception as e:
            print(f"获取住宿信息失败: {e}")
            return []
    
    def _hotel_name_similarity(self, required_name: str, hotel_name: str) -> bool:
        """增强的酒店名称匹配算法"""
        # 基本匹配
        if required_name == hotel_name or required_name in hotel_name or hotel_name in required_name:
            return True
        
        # 去除常见后缀和括号进行匹配
        required_clean = required_name.replace('酒店', '').replace('公寓', '').replace('宾馆', '')
        required_clean = required_clean.split('(')[0].strip()
        
        hotel_clean = hotel_name.replace('酒店', '').replace('公寓', '').replace('宾馆', '')
        hotel_clean = hotel_clean.split('(')[0].strip()
        
        if required_clean in hotel_clean or hotel_clean in required_clean:
            return True
        
        # 关键词匹配
        required_keywords = [w for w in required_clean.split() if len(w) > 1]
        hotel_keywords = [w for w in hotel_clean.split() if len(w) > 1]
        
        if required_keywords and hotel_keywords:
            match_count = sum(1 for req_kw in required_keywords 
                            for hotel_kw in hotel_keywords 
                            if req_kw in hotel_kw or hotel_kw in req_kw)
            if match_count >= len(required_keywords) * 0.5:  # 至少50%关键词匹配
                return True
        
        return False
    


    
    def _clean_json_response(self, response: str) -> str:
        """清理LLM响应，提取有效的JSON"""
        try:
            # 移除可能的markdown标记
            response = response.strip()
            
            # 处理markdown代码块
            if '```json' in response:
                start = response.find('```json') + 7
                end = response.find('```', start)
                if end != -1:
                    response = response[start:end].strip()
            elif '```' in response:
                start = response.find('```') + 3
                end = response.find('```', start)
                if end != -1:
                    response = response[start:end].strip()
            
            # 查找JSON开始和结束
            start_idx = response.find('{')
            if start_idx == -1:
                return response
            
            # 找到匹配的结束括号
            brace_count = 0
            end_idx = -1
            for i in range(start_idx, len(response)):
                if response[i] == '{':
                    brace_count += 1
                elif response[i] == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        end_idx = i
                        break
            
            if end_idx != -1:
                return response[start_idx:end_idx + 1]
            else:
                return response[start_idx:]
                
        except Exception as e:
            print(f"JSON清理失败: {e}")
            return response
    
    def _generate_fallback_itinerary(self, parsed_query: Dict[str, Any]) -> List[Dict[str, Any]]:
        """生成备用行程"""
        itinerary = []
        
        for day in range(1, parsed_query["days"] + 1):
            day_activities = []
            
            if day == 1:
                # 第一天：交通到达
                day_activities.append({
                    "type": "train",
                    "start_time": "08:00",
                    "end_time": "12:00",
                    "start": f"{parsed_query['start_city']}站",
                    "end": f"{parsed_query['target_city']}站",
                    "cost": 200.0 * parsed_query["people_number"],
                    "tickets": parsed_query["people_number"],
                    "TrainID": "G001",
                    "transports": []
                })
            
            # 添加景点活动
            day_activities.append({
                "type": "attraction",
                "position": f"{parsed_query['target_city']}景点{day}",
                "start_time": "14:00",
                "end_time": "16:00",
                "cost": 50.0 * parsed_query["people_number"],
                "tickets": parsed_query["people_number"],
                "transports": []
            })
            
            # 添加用餐
            day_activities.append({
                "type": "dinner",
                "position": f"{parsed_query['target_city']}餐厅{day}",
                "start_time": "18:00",
                "end_time": "19:00",
                "cost": 100.0 * parsed_query["people_number"],
                "transports": []
            })
            
            # 添加住宿（除了最后一天）
            if day < parsed_query["days"]:
                day_activities.append({
                    "type": "accommodation",
                    "position": f"{parsed_query['target_city']}酒店",
                    "start_time": "20:00",
                    "end_time": "24:00",
                    "cost": 300.0,
                    "room_type": 2,
                    "rooms": 1,
                    "transports": []
                })
            
            itinerary.append({
                "day": day,
                "activities": day_activities
            })
        
        return itinerary
    
    def _validate_and_optimize(self, itinerary: List[Dict[str, Any]], constraints: Dict[str, Any]) -> List[Dict[str, Any]]:
        """验证和优化行程"""
        try:
            # 修复：分别处理名称约束和类型约束
            required_attraction_names = constraints.get("required_attraction_names", [])
            required_attraction_types = constraints.get("required_attraction_types", [])
            
            # 如果两个都为空，则使用旧的 attraction_preferences 字段（兼容性）
            if not required_attraction_names and not required_attraction_types:
                old_required = constraints.get("attraction_preferences", [])
                if old_required:
                    required_attraction_names = old_required
            
            if required_attraction_names or required_attraction_types:
                if required_attraction_names:
                    print(f"检查必须景点名称: {required_attraction_names}")
                if required_attraction_types:
                    print(f"检查必须景点类型: {required_attraction_types}")
                
                # 获取行程中所有城市
                cities = set()
                for day_info in itinerary:
                    activities = day_info.get("activities", [])
                    for activity in activities:
                        position = activity.get("position", "")
                        if position:
                            for city in ["北京", "上海", "南京", "苏州", "杭州", "深圳", "成都", "武汉", "广州", "重庆"]:
                                if city in position:
                                    cities.add(city)
                                    break
                
                # 收集行程中的所有景点及其类型
                included_attractions = {}  # {name: type}
                for day_info in itinerary:
                    for activity in day_info.get("activities", []):
                        if activity.get("type") == "attraction":
                            attraction_name = activity.get("position", "")
                            # 从RAG知识库获取景点类型
                            attraction_type = None
                            for city in cities:
                                results = self.rag_retriever.search_attractions(attraction_name, city, top_k=5)
                                for result in results:
                                    if result.get("name") == attraction_name:
                                        attraction_type = result.get("type", "")
                                        break
                                if attraction_type:
                                    break
                            included_attractions[attraction_name] = attraction_type or ""
                
                # 检查名称约束
                missing_names = []
                if required_attraction_names:
                    for required in required_attraction_names:
                        if not any(required in name or name in required for name in included_attractions.keys()):
                            missing_names.append(required)
                
                # 检查类型约束
                missing_types = []
                if required_attraction_types:
                    for required_type in required_attraction_types:
                        if not any(attr_type == required_type for attr_type in included_attractions.values()):
                            missing_types.append(required_type)
                
                if missing_names:
                    print(f"警告：行程中缺少用户要求的景点名称！")
                    print(f"建议在下次生成时优先选择: {missing_names}")
                
                if missing_types:
                    print(f"警告：行程中缺少用户要求的景点类型！")
                    print(f"建议在下次生成时优先选择: {missing_types}")
                
                if not missing_names and not missing_types:
                    print(f"用户要求的景点已全部包含: {list(included_attractions.keys())}")
            
            # ：验证用餐时间是否合规
            meal_time_violations = []
            for day_idx, day_info in enumerate(itinerary):
                for activity in day_info.get("activities", []):
                    activity_type = activity.get("type", "")
                    if activity_type in ["lunch", "dinner"]:
                        start_time = activity.get("start_time", "")
                        end_time = activity.get("end_time", "")
                        
                        if not self._validate_meal_time(start_time, end_time):
                            meal_time_violations.append({
                                "day": day_idx + 1,
                                "type": activity_type,
                                "position": activity.get("position", ""),
                                "time": f"{start_time}-{end_time}"
                            })
            
            if meal_time_violations:
                print(f"发现用餐时间违规: {len(meal_time_violations)}处")
                for violation in meal_time_violations:
                    print(f"  Day {violation['day']}: {violation['type']} at {violation['position']} ({violation['time']})")
            else:
                print("用餐时间检查通过")
            
            # ：验证营业时间是否合规
            opening_hour_violations = []
            for day_idx, day_info in enumerate(itinerary):
                for activity in day_info.get("activities", []):
                    activity_type = activity.get("type", "")
                    if activity_type in ["attraction", "lunch", "dinner"]:
                        position = activity.get("position", "")
                        start_time = activity.get("start_time", "")
                        end_time = activity.get("end_time", "")
                        
                        if not self._validate_activity_opening_hours(position, start_time, end_time, activity_type):
                            opening_hour_violations.append({
                                "day": day_idx + 1,
                                "type": activity_type,
                                "position": position,
                                "time": f"{start_time}-{end_time}"
                            })
            
            if opening_hour_violations:
                print(f"发现营业时间违规: {len(opening_hour_violations)}处")
                for violation in opening_hour_violations:
                    print(f"  Day {violation['day']}: {violation['type']} at {violation['position']} ({violation['time']})")
            else:
                print("营业时间检查通过")
                
            return itinerary
            
        except Exception as e:
            print(f"验证过程中出现异常: {e}")
            return itinerary
    


    

    
    def _calculate_transport_start_time(self, arrival_time: str) -> str:
        """计算交通开始时间（比到达时间早30分钟）"""
        try:
            hour, minute = map(int, arrival_time.split(':'))
            minute -= 30
            if minute < 0:
                minute += 60
                hour -= 1
            if hour < 0:
                hour = 23
            return f"{hour:02d}:{minute:02d}"
        except:
            return "08:30"  # 默认值
    



    def _ensure_transport_completeness(self, itinerary: List[Dict[str, Any]], people_number: int) -> List[Dict[str, Any]]:
        """确保所有不同位置的活动之间都有交通信息"""
        try:
            print("   检查交通信息完整性...")
            fixed_count = 0
            
            # 关键修复：跨天跟踪位置，不要在每天重置
            prev_position = None
            
            for day_idx, day_info in enumerate(itinerary):
                activities = day_info.get("activities", [])
                
                for activity_idx, activity in enumerate(activities):
                    activity_type = activity.get("type", "")
                    current_position = activity.get("position", "")
                    
                    # 修复：城际交通的transports处理逻辑
                    if activity_type in ["train", "airplane"]:
                        # 关键修复：区分第1天和其他天的城际交通
                        is_first_activity = (day_idx == 0 and activity_idx == 0)  # 计算day_idx和activity_idx
                        
                        if is_first_activity:
                            # 第1天第1个活动（去程）：transports应该为空，因为这是起始点
                            if activity.get("transports"):
                                activity["transports"] = []
                                print(f"   第1天去程交通: transports设为空（起始点）")
                        else:
                            # 其他城际交通（返程）：需要有transports表示如何到达车站
                            transports = activity.get("transports", [])
                            if not transports and prev_position:
                                # 使用新的交通生成器
                                station_position = activity.get("start", current_position)
                                if prev_position != station_position:
                                    departure_time = activity.get("start_time", "08:00")
                                    transport_start_time = self.transport_generator.calculate_transport_start_time(departure_time, 90)
                                    
                                    # 推断城市
                                    city = self._infer_city_from_location(prev_position, station_position)
                                    
                                    transport_path = self.transport_generator.generate_transport_path(
                                        city=city,
                                        start_location=prev_position,
                                        end_location=station_position,
                                        start_time=transport_start_time,
                                        people_number=people_number
                                    )
                                    
                                    if transport_path:
                                        activity["transports"] = transport_path
                                        print(f"   为返程交通生成transports: {prev_position} → {station_position}")
                                        fixed_count += 1
                                    else:
                                        print(f"   无法为返程交通生成transports: {prev_position} → {station_position}")
                            
                            print(f"   返程交通: {current_position} (保留transports)")
                        
                        # 更新前一个位置为城际交通的终点
                        prev_position = activity.get("end", current_position)
                        continue
                    
                    # 检查是否需要交通信息（非城际交通活动）
                    if prev_position and prev_position != current_position and current_position:
                        transports = activity.get("transports", [])
                        
                        if not transports or transports == []:
                            print(f"   🚇 为{activity_type}({current_position})补充交通信息 (从 {prev_position})")
                            
                            # 尝试生成真实交通路径
                            transport_path = self._create_real_transport_path(
                                prev_position, 
                                current_position, 
                                activity.get("start_time", "09:00"), 
                                people_number
                            )
                            
                            if transport_path:
                                activity["transports"] = transport_path
                                print(f"     生成交通路径: {prev_position} → {current_position}")
                                fixed_count += 1
                            else:
                                # 关键修复：尝试生成更合理的默认交通路径
                                print(f"     无法生成真实交通路径: {prev_position} → {current_position}")
                                
                                # 计算两地的实际距离
                                city = self._infer_city_from_location(prev_position, current_position)
                                distance = 0
                                try:
                                    from chinatravel.environment.tools.poi.apis import Poi
                                    poi_search = Poi()
                                    start_coord = poi_search.search(city, prev_position)
                                    end_coord = poi_search.search(city, current_position)
                                    
                                    if isinstance(start_coord, tuple) and isinstance(end_coord, tuple):
                                        from geopy.distance import geodesic
                                        distance = geodesic(start_coord, end_coord).kilometers
                                        print(f"         📏 实际距离: {distance:.2f}km")
                                except Exception as e:
                                    print(f"         距离计算失败: {e}")
                                    distance = 5.0  # 默认5公里
                                
                                # 根据距离选择合理的交通方式
                                start_time = self._calculate_transport_start_time(activity.get("start_time", "09:00"))
                                if distance <= 2.0:
                                    # 短距离：步行 - 使用新工具类
                                    duration = CostCalculator.calculate_walk_duration(distance)
                                    end_time = TimeUtils.add_hours(start_time, duration)
                                    
                                    activity["transports"] = [{
                                        "start": prev_position,
                                        "end": current_position,
                                        "mode": "walk",
                                        "start_time": start_time,
                                        "end_time": end_time,
                                        "cost": 0.0,
                                        "distance": round(distance, 2),  # 保持2位小数
                                        "price": 0.0
                                    }]
                                    print(f"     🚶 使用Transportation API步行计算: {prev_position} → {current_position} ({distance:.2f}km, {start_time}→{end_time})")
                                elif distance <= 15.0:
                                    # 中等距离：地铁（三阶段格式）
                                    # 修复：生成三阶段地铁交通（walk→metro→walk）
                                    walk_distance = 0.5
                                    metro_distance = max(0.1, distance - 2 * walk_distance)
                                    
                                    # 使用新工具类计算时间
                                    walk1_duration = CostCalculator.calculate_walk_duration(walk_distance)
                                    metro_duration = CostCalculator.calculate_metro_duration(metro_distance)
                                    walk2_duration = CostCalculator.calculate_walk_duration(walk_distance)
                                    
                                    # 计算各阶段结束时间
                                    end_time1 = TimeUtils.add_hours(start_time, walk1_duration)
                                    end_time2 = TimeUtils.add_hours(end_time1, metro_duration)
                                    end_time_final = TimeUtils.add_hours(end_time2, walk2_duration)
                                    
                                    # 计算地铁费用
                                    price = CostCalculator.calculate_metro_price(metro_distance)
                                    
                                    activity["transports"] = [
                                        {
                                            "start": prev_position,
                                            "end": f"{prev_position}-地铁站",
                                            "mode": "walk",
                                            "start_time": start_time,
                                            "end_time": end_time1,
                                            "cost": 0.0,
                                            "distance": round(walk_distance, 2),
                                            "price": 0.0
                                        },
                                        {
                                            "start": f"{prev_position}-地铁站",
                                            "end": f"{current_position}-地铁站",
                                            "mode": "metro",
                                            "start_time": end_time1,
                                            "end_time": end_time2,
                                            "cost": price * people_number,
                                            "distance": round(metro_distance, 2),
                                            "tickets": people_number,
                                            "price": price
                                        },
                                        {
                                            "start": f"{current_position}-地铁站",
                                            "end": current_position,
                                            "mode": "walk",
                                            "start_time": end_time2,
                                            "end_time": end_time_final,
                                            "cost": 0.0,
                                            "distance": round(walk_distance, 2),
                                            "price": 0.0
                                        }
                                    ]
                                    print(f"     🚇 使用默认三阶段地铁: {prev_position} → {current_position} ({distance:.2f}km, {price}元)")
                                else:
                                    # 长距离：出租车 - 使用新工具类
                                    price = CostCalculator.calculate_taxi_price(distance)
                                    duration = CostCalculator.calculate_taxi_duration(distance)
                                    end_time = TimeUtils.add_hours(start_time, duration)
                                    
                                    activity["transports"] = [{
                                        "start": prev_position,
                                        "end": current_position,
                                        "mode": "taxi",
                                        "start_time": start_time,
                                        "end_time": end_time,
                                        "cost": round(price, 2),  # 出租车cost=price（1辆车的费用）
                                        "distance": round(distance, 2),  # 保持2位小数
                                        "cars": 1,
                                        "price": round(price, 2)
                                    }]
                                    print(f"     🚕 使用Transportation API出租车计算: {prev_position} → {current_position} ({distance:.2f}km, {price:.2f}元)")
                                
                                fixed_count += 1
                        else:
                            # ：验证现有交通路径的起点和终点
                            if transports:
                                first_transport = transports[0]
                                last_transport = transports[-1]
                                
                                # 验证起点
                                if first_transport.get("start") != prev_position:
                                    print(f"   修复交通起点: {first_transport.get('start')} → {prev_position}")
                                    first_transport["start"] = prev_position
                                    fixed_count += 1
                                
                                # 验证终点
                                if last_transport.get("end") != current_position:
                                    print(f"   修复交通终点: {last_transport.get('end')} → {current_position}")
                                    last_transport["end"] = current_position
                                    fixed_count += 1
                    
                    # 更新前一个位置（非城际交通活动）
                    prev_position = current_position
            
            if fixed_count > 0:
                print(f"   补充了 {fixed_count} 个缺失的交通路径")
            else:
                print(f"   交通信息完整性检查通过")
            
            return itinerary
            
        except Exception as e:
            print(f"   交通完整性检查失败: {e}")
            return itinerary




    def _validate_required_attractions(self, itinerary: List[Dict[str, Any]], constraints: Dict[str, Any]) -> List[Dict[str, Any]]:
        """验证用户要求的景点是否被包含在行程中"""
        try:
            # 修复：分别处理名称约束和类型约束
            required_attraction_names = constraints.get("required_attraction_names", [])
            required_attraction_types = constraints.get("required_attraction_types", [])
            
            # 如果两个都为空，则使用旧的 attraction_preferences 字段（兼容性）
            if not required_attraction_names and not required_attraction_types:
                old_required = constraints.get("attraction_preferences", [])
                if not old_required:
                    print("   无特定景点要求")
                    return itinerary
                # 假设旧字段都是名称
                required_attraction_names = old_required
            
            if required_attraction_names:
                print(f"   检查必须景点名称: {required_attraction_names}")
            if required_attraction_types:
                print(f"   检查必须景点类型: {required_attraction_types}")
            
            # 获取行程中所有城市
            cities = set()
            for day_info in itinerary:
                activities = day_info.get("activities", [])
                for activity in activities:
                    if activity.get("type") in ["attraction", "accommodation", "restaurant"]:
                        position = activity.get("position", "")
                        if position:
                            # 尝试从 RAG 知识库获取城市信息
                            for city in ["北京", "上海", "南京", "苏州", "杭州", "深圳", "成都", "武汉", "广州", "重庆"]:
                                if city in position:
                                    cities.add(city)
                                    break
            
            # 收集行程中的所有景点及其类型
            included_attractions = {}  # {name: type}
            for day_info in itinerary:
                activities = day_info.get("activities", [])
                for activity in activities:
                    if activity.get("type") == "attraction":
                        position = activity.get("position", "")
                        if position:
                            # 关键：从RAG知识库获取景点的类型信息
                            attraction_type = None
                            for city in cities:
                                results = self.rag_retriever.search_attractions(position, city, top_k=5)
                                for result in results:
                                    if result.get("name") == position:
                                        attraction_type = result.get("type", "")
                                        break
                                if attraction_type:
                                    break
                            included_attractions[position] = attraction_type or ""
            
            print(f"   行程中的景点: {list(included_attractions.keys())}")
            
            # 修复：分别检查名称约束和类型约束
            found_required_name = False
            if required_attraction_names:
                for required in required_attraction_names:
                    for included in included_attractions.keys():
                        if required in included or included in required:
                            print(f"   找到要求的景点名称: {included} (匹配 {required})")
                            found_required_name = True
                            break
                    if found_required_name:
                        break
            else:
                found_required_name = True  # 没有名称约束，视为满足
            
            found_required_type = False
            if required_attraction_types:
                for required_type in required_attraction_types:
                    for name, attr_type in included_attractions.items():
                        if attr_type == required_type:
                            print(f"   找到要求的景点类型: {name} (类型: {attr_type})")
                            found_required_type = True
                            break
                    if found_required_type:
                        break
            else:
                found_required_type = True  # 没有类型约束，视为满足
            
            # 关键：只有当所有约束都满足时，才视为成功
            if not found_required_name:
                print(f"   警告：行程中缺少用户要求的景点名称！")
                print(f"   建议在下次生成时优先选择: {required_attraction_names}")
            
            if not found_required_type:
                print(f"   警告：行程中缺少用户要求的景点类型！")
                print(f"   建议在下次生成时优先选择: {required_attraction_types}")
            
            if found_required_name and found_required_type:
                print(f"   用户要求的景点已被满足")
            
            return itinerary
            
        except Exception as e:
            print(f"   必须景点验证失败: {e}")
            import traceback
            traceback.print_exc()
            return itinerary



