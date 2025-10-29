"""
POI选择器模块
提供严格的景点、餐厅、酒店选择逻辑，在选择时就验证所有约束
"""

from typing import Dict, List, Any, Optional, Tuple, Set
from .planning_validators import PlanningValidators, BudgetValidator, DistanceValidator


class StrictPOISelector:
    """严格的POI选择器 - 选择时验证所有约束"""
    
    def __init__(self, rag_retriever, poi_api, constraints: Dict[str, Any], prepared_data: Dict[str, List] = None, transport_generator=None):
        self.rag_retriever = rag_retriever
        self.poi_api = poi_api
        self.constraints = constraints
        self.prepared_data = prepared_data or {}  # 预先准备好的数据（餐厅、景点等）
        #  新增：累计景点费用
        self.accumulated_attraction_cost = 0.0
        self.transport_generator = transport_generator  # 交通生成器，用于检查可达性
    
    def select_attraction(self, 
                         city: str,
                         current_location: str,
                         time_window: Tuple[str, str],
                         people_number: int,
                         used_attractions: Set[str],
                         max_distance: float = 30.0) -> Optional[Dict[str, Any]]:
        """严格选择景点 - 在选择时验证所有约束
        
        Args:
            city: 城市
            current_location: 当前位置
            time_window: 可用时间窗口 (start, end)
            people_number: 人数
            used_attractions: 已使用的景点集合
            max_distance: 最大距离限制
        
        Returns:
            符合所有约束的景点，如果没有则返回None
        """
        # 获取约束条件
        #  使用新字段名（名称和类型分离）
        required_attraction_names = self.constraints.get("required_attraction_names", [])
        required_attraction_types = self.constraints.get("required_attraction_types", [])
        required_attractions = required_attraction_names + required_attraction_types  # 合并
        
        forbidden_attraction_names = self.constraints.get("forbidden_attraction_names", [])
        forbidden_attraction_types = self.constraints.get("forbidden_attraction_types", [])
        forbidden_attractions = forbidden_attraction_names + forbidden_attraction_types  # 合并
        
        free_only = self.constraints.get("free_attractions_only", False)
        
        # 搜索候选景点
        candidates = self._search_attraction_candidates(city, required_attractions)
        
        # 获取当前位置坐标
        current_coord = self.poi_api.search(city, current_location)
        if isinstance(current_coord, str):
            current_coord = None
        
        #  关键修复：按优先级分层排序候选景点
        exact_match_candidates = []   # 精确匹配用户要求的景点名称
        fuzzy_match_candidates = []   # 模糊匹配用户要求的景点名称
        type_match_candidates = []     # 类型匹配用户要求的景点类型
        normal_candidates = []         # 其他景点
        
        for attraction in candidates:
            name = attraction.get("name", "")
            attr_type = attraction.get("type", "")
            
            #  关键修复：检查是否是用户要求的景点（名称或类型）
            is_name_required = any(name == req or req in name or name in req for req in required_attractions)
            is_type_required = attr_type in required_attraction_types  #  新增：检查类型
            is_user_required = is_name_required or is_type_required  #  新增：合并判断
            if is_user_required:
                match_reason = "名称" if is_name_required else f"类型({attr_type})"
                print(f"      🔍 开始验证用户要求的景点: {name} (匹配原因: {match_reason})")
            
            # 跳过已使用的景点
            if name in used_attractions:
                if is_user_required:
                    print(f"      ❌ 景点已使用: {name}")
                continue
            
            # 跳过禁止的景点
            if any(forbidden in name for forbidden in forbidden_attractions):
                if is_user_required:
                    print(f"      ❌ 景点被禁止: {name}")
                continue
            
            # 检查免费景点约束
            price = float(attraction.get("price", 0))
            is_valid, error_msg = BudgetValidator.check_free_attraction_constraint(price, self.constraints)
            if not is_valid:
                if is_user_required:
                    print(f"      ❌ 不满足免费景点约束: {name} (价格:{price}元)")
                continue
            
            #  新增：检查景点预算约束
            attraction_budget = self.constraints.get("attraction_budget", {})
            if attraction_budget and attraction_budget.get("total"):
                total_budget = attraction_budget.get("total")
                current_cost = price * people_number
                new_total = self.accumulated_attraction_cost + current_cost
                
                if new_total > total_budget:
                    if is_user_required:
                        print(f"      ⚠️ 景点预算不足: {name} (当前累计:{self.accumulated_attraction_cost:.0f}元 + 本次:{current_cost:.0f}元 = {new_total:.0f}元 > 预算:{total_budget}元)")
                        #  对于用户要求的景点，即使超预算也保留（但会在后面按价格排序）
                    else:
                        # 普通景点超预算直接跳过
                        continue
            
            # 检查距离和交通可达性
            if current_coord:
                attraction_coord = self.poi_api.search(city, name)
                if isinstance(attraction_coord, tuple):
                    is_valid, distance, error_msg = DistanceValidator.check_poi_distance(
                        current_coord, attraction_coord, max_distance
                    )
                    
                    # 🆕 关键优化：对于必须景点，允许超出基础距离限制（但不能太远，且会给出预算警告）
                    if not is_valid:
                        if is_user_required:
                            # 检查是否是精确匹配的必须景点名称
                            is_exact_required = any(name == req for req in required_attraction_names)
                            
                            if is_exact_required and distance <= 15.0:  # 必须景点最多允许15km
                                print(f"      ⚠️ 必须景点超出基础距离限制: {name} (距离{distance:.2f}km > {max_distance}km)")
                                print(f"      💡 由于是用户明确要求的景点，将尝试安排（可能需要额外交通预算）")
                                # 标记为需要特殊处理
                                attraction['_requires_extra_budget'] = True
                                attraction['_distance'] = distance
                            else:
                                print(f"      ❌ 距离过远: {name} (距离{distance:.2f}km > {max_distance}km)")
                                continue
                        else:
                            continue
                    else:
                        # 距离在限制范围内
                        attraction['_distance'] = distance
                    
                    #  新增：强制步行模式下更严格的距离限制
                    force_walk = self.constraints.get("force_walk_mode", False)
                    if force_walk and distance > 2.0:
                        # 必须景点例外处理
                        is_exact_required = any(name == req for req in required_attraction_names)
                        if is_exact_required:
                            print(f"      ⚠️ 强制步行模式下，必须景点距离过远: {name} (距离{distance:.2f}km > 2.0km)")
                            print(f"      💡 将临时放宽交通限制以安排此必须景点")
                            attraction['_requires_metro_or_taxi'] = True
                        else:
                            if is_user_required:
                                print(f"      ❌ 强制步行模式，距离过远: {name} (距离{distance:.2f}km > 2.0km)")
                            continue
                    
                    #  新增：检查交通可达性（任何距离都需检查，特别是0.7-1.5km的gap）
                    if distance > 0.5:  #  从0.7降低到0.5，确保捕获所有可能有交通限制的距离
                        if not self._check_transport_reachability(city, current_location, name, distance, people_number):
                            if is_user_required:
                                print(f"      ❌ 交通不可达: {name} (距离{distance:.2f}km)")
                            print(f"      ⚠️ 跳过交通不可达的景点: {name} (距离{distance:.2f}km)")
                            continue
            
            # 检查营业时间是否与时间窗口兼容
            start_time, end_time = time_window
            is_valid, error_msg = PlanningValidators.validate_opening_hours(
                attraction, start_time, end_time, "attraction"
            )
            if not is_valid:
                if is_user_required:
                    print(f"      ❌ 营业时间不匹配: {name} (时间窗口:{start_time}-{end_time}, 原因:{error_msg})")
                continue
            
            #  关键修复：区分精确匹配、模糊匹配和类型匹配
            is_exact_match = any(name == req for req in required_attractions)
            is_fuzzy_match = any((req in name or name in req) and name != req for req in required_attractions)
            is_type_match = attr_type in required_attraction_types  #  新增：类型匹配
            
            if is_exact_match:
                # 🔥 最高优先级：精确匹配用户明确要求的景点名称
                exact_match_candidates.append(attraction)
                print(f"      ⭐⭐⭐ 用户要求的景点通过所有验证（精确匹配名称）: {name}")
            elif is_fuzzy_match:
                # 🔥 次高优先级：模糊匹配用户要求的景点名称
                fuzzy_match_candidates.append(attraction)
                print(f"      ⭐⭐ 用户要求的景点通过所有验证（模糊匹配名称）: {name}")
            elif is_type_match:
                # 🔥 第三优先级：类型匹配用户要求的景点类型
                type_match_candidates.append(attraction)
                print(f"      ⭐ 用户要求的景点通过所有验证（类型匹配: {attr_type}）: {name}")
            else:
                normal_candidates.append(attraction)
        
        #  关键修复：优先级排序 - 精确匹配名称 > 模糊匹配名称 > 类型匹配 > 普通景点
        # 🆕 重要：在每个优先级内部进行排序，但保持优先级顺序
        
        #  新增：根据不同约束优化排序
        attraction_budget = self.constraints.get("attraction_budget", {})
        force_walk = self.constraints.get("force_walk_mode", False)
        
        # 策略1：如果有景点预算约束，按价格排序（便宜的优先）
        if attraction_budget and attraction_budget.get("total"):
            total_budget = attraction_budget.get("total")
            remaining_budget = total_budget - self.accumulated_attraction_cost
            print(f"      💰 景点预算模式（剩余{remaining_budget:.0f}元），优先选择便宜景点")
            #  关键：保持用户要求景点的优先级，但在同一优先级内按价格排序
            exact_match_candidates = sorted(exact_match_candidates, key=lambda x: float(x.get('price', 0)))
            fuzzy_match_candidates = sorted(fuzzy_match_candidates, key=lambda x: float(x.get('price', 0)))
            type_match_candidates = sorted(type_match_candidates, key=lambda x: float(x.get('price', 0)))
            normal_candidates = sorted(normal_candidates, key=lambda x: float(x.get('price', 0)))
        # 策略2：如果预算紧张或强制步行模式，按距离排序
        elif force_walk or (max_distance and max_distance <= 4.0):
            # 🆕 关键修复：即使预算紧张，精确匹配的必须景点也要优先
            # 只对模糊匹配和普通景点按距离排序
            if exact_match_candidates:
                print(f"      ⭐ 优先安排用户明确要求的景点（不受距离限制影响）")
            # 在各自优先级内按距离排序
            exact_match_candidates = sorted(exact_match_candidates, key=lambda x: x.get('_distance', 999))
            fuzzy_match_candidates = sorted(fuzzy_match_candidates, key=lambda x: x.get('_distance', 999))
            type_match_candidates = sorted(type_match_candidates, key=lambda x: x.get('_distance', 999))
            normal_candidates = sorted(normal_candidates, key=lambda x: x.get('_distance', 999))
        else:
            # 默认策略：在各自优先级内按距离排序
            exact_match_candidates = sorted(exact_match_candidates, key=lambda x: x.get('_distance', 999))
            fuzzy_match_candidates = sorted(fuzzy_match_candidates, key=lambda x: x.get('_distance', 999))
            type_match_candidates = sorted(type_match_candidates, key=lambda x: x.get('_distance', 999))
            normal_candidates = sorted(normal_candidates, key=lambda x: x.get('_distance', 999))
        
        # 🔥 最终组合：严格保持优先级顺序（精确匹配名称 > 模糊匹配名称 > 类型匹配 > 普通）
        all_candidates = exact_match_candidates + fuzzy_match_candidates + type_match_candidates + normal_candidates
        
        # 🔍 调试：打印优先级分布
        if exact_match_candidates or fuzzy_match_candidates or type_match_candidates:
            print(f"      📊 景点候选优先级分布: 精确{len(exact_match_candidates)}个, 模糊{len(fuzzy_match_candidates)}个, 类型{len(type_match_candidates)}个, 普通{len(normal_candidates)}个")
        
        if all_candidates and (force_walk or (max_distance and max_distance <= 4.0)):
            first_candidate = all_candidates[0]
            is_exact = first_candidate in exact_match_candidates
            distance_info = first_candidate.get('_distance', 0)
            if is_exact and distance_info > max_distance:
                print(f"      ⭐ 选择必须景点: {first_candidate.get('name')} (距离{distance_info:.1f}km，超出基础限制但优先安排)")
            elif distance_info:
                print(f"      🚶 预算紧张模式，选择近距离景点（{distance_info:.1f}km）")
        
        if all_candidates:
            selected = all_candidates[0]
            
            # 🆕 标记是否是必须景点（用于交通生成时的特殊处理）
            is_exact_required = selected in exact_match_candidates
            if is_exact_required:
                selected['_is_required_exact_match'] = True
            
            #  新增：更新累计景点费用
            selected_price = float(selected.get('price', 0))
            selected_cost = selected_price * people_number
            self.accumulated_attraction_cost += selected_cost
            
            distance_info = f", 距离:{selected.get('_distance', 0):.1f}km" if selected.get('_distance') else ""
            required_mark = " ⭐(必须景点)" if is_exact_required else ""
            print(f"   ✅ 严格选择景点: {selected.get('name')}{required_mark} "
                  f"(价格:{selected.get('price')}元, "
                  f"营业:{selected.get('opentime')}-{selected.get('endtime')}{distance_info})")
            
            #  打印景点预算使用情况
            attraction_budget = self.constraints.get("attraction_budget", {})
            if attraction_budget and attraction_budget.get("total"):
                total_budget = attraction_budget.get("total")
                print(f"      💰 景点预算使用: {self.accumulated_attraction_cost:.0f}元 / {total_budget}元 ({self.accumulated_attraction_cost/total_budget*100:.1f}%)")
            
            return selected
        
        print(f"   ❌ 未找到符合所有约束的景点")
        return None
    
    def select_restaurant(self,
                         city: str,
                         current_location: str,
                         meal_type: str,
                         arrival_time: str,
                         people_number: int,
                         used_restaurants: Set[str],
                         max_distance: float = 30.0) -> Optional[Dict[str, Any]]:
        """严格选择餐厅 - 在选择时验证所有约束
        
        Args:
            city: 城市
            current_location: 当前位置
            meal_type: 用餐类型 (lunch/dinner/breakfast)
            arrival_time: 当前时间（用于计算交通）
            people_number: 人数
            used_restaurants: 已使用的餐厅集合
            max_distance: 最大距离限制
        
        Returns:
            符合所有约束的餐厅，如果没有则返回None
        """
        # 获取约束条件
        required_restaurants = self.constraints.get("required_restaurants", [])
        forbidden_restaurants = self.constraints.get("forbidden_restaurants", [])
        required_types = self.constraints.get("required_restaurant_types", [])
        forbidden_types = self.constraints.get("forbidden_restaurant_types", [])
        restaurant_budget = self.constraints.get("restaurant_budget", {})
        
        #  关键修复：定义用餐时段
        if meal_type == "lunch":
            meal_window_start = 11 * 60  # 11:00
            meal_window_end = 14 * 60     # 14:00
        elif meal_type == "dinner":
            meal_window_start = 17 * 60  # 17:00
            meal_window_end = 20 * 60     # 20:00
        elif meal_type == "breakfast":
            meal_window_start = 6 * 60   # 06:00
            meal_window_end = 9 * 60      # 09:00
        else:
            meal_window_start = 0
            meal_window_end = 24 * 60
        
        # 搜索候选餐厅
        candidates = self._search_restaurant_candidates(city, required_restaurants, required_types)
        
        # 获取当前位置坐标
        current_coord = self.poi_api.search(city, current_location)
        if isinstance(current_coord, str):
            current_coord = None
        
        # 按优先级排序候选餐厅
        priority_candidates = []
        normal_candidates = []
        over_budget_candidates = []  #  新增：记录超预算但其他条件符合的餐厅
        
        current_time_minutes = PlanningValidators.time_to_minutes(arrival_time)
        
        for restaurant in candidates:
            name = restaurant.get("name", "")
            cuisine = restaurant.get("cuisine", "")
            price = float(restaurant.get("price", 0))
            
            # 跳过已使用的餐厅
            if name in used_restaurants:
                continue
            
            # 跳过禁止的餐厅
            if any(forbidden in name for forbidden in forbidden_restaurants):
                continue
            
            # 跳过禁止的餐厅类型
            if forbidden_types and cuisine:
                if any(ft in cuisine or cuisine in ft for ft in forbidden_types):
                    continue
            
            #  修改：检查预算约束，但记录超预算的餐厅作为备选
            is_valid, error_msg = BudgetValidator.check_restaurant_budget(
                price, people_number, self.constraints
            )
            is_over_budget = not is_valid
            if is_over_budget:
                # 不直接跳过，继续检查其他约束
                pass
            
            #  关键修复：预估交通时间，确保能在用餐时段内到达
            estimated_arrival_minutes = current_time_minutes
            
            if current_coord:
                restaurant_coord = self.poi_api.search(city, name)
                if isinstance(restaurant_coord, tuple):
                    # 检查距离
                    is_valid, distance, error_msg = DistanceValidator.check_poi_distance(
                        current_coord, restaurant_coord, max_distance
                    )
                    if not is_valid:
                        continue
                    
                    #  新增：强制步行模式下更严格的距离限制
                    force_walk = self.constraints.get("force_walk_mode", False)
                    if force_walk and distance > 2.0:
                        print(f"      ⚠️ 强制步行模式，跳过距离过远的餐厅: {name} (距离{distance:.2f}km > 2.0km)")
                        continue
                    
                    #  新增：检查交通可达性（任何距离都需检查，特别是0.7-1.5km的gap）
                    if distance > 0.5:  #  从0.7降低到0.5，确保捕获所有可能有交通限制的距离
                        if not self._check_transport_reachability(city, current_location, name, distance, people_number):
                            print(f"      ⚠️ 跳过交通不可达的餐厅: {name} (距离{distance:.2f}km)")
                            continue
                    
                    #  保存距离信息用于后续排序
                    restaurant['_distance'] = distance
                    
                    #  关键：估算交通时间
                    if distance <= 1.0:
                        estimated_travel_minutes = int(distance / 5.0 * 60)  # 步行5km/h
                    elif distance <= 20.0:
                        estimated_travel_minutes = int(distance / 30.0 * 60) + 10  # 地铁30km/h + 等待
                    else:
                        estimated_travel_minutes = int(distance / 40.0 * 60)  # 出租车40km/h
                    
                    estimated_arrival_minutes = current_time_minutes + estimated_travel_minutes
                    
                    #  验证估算到达时间是否在用餐时段内
                    if estimated_arrival_minutes >= meal_window_end:
                        print(f"   ⏰ 跳过距离过远的餐厅: {name} (估算到达{PlanningValidators.minutes_to_time(estimated_arrival_minutes)}，超过{meal_type}时段)")
                        continue
            
            # 计算用餐时间（基于估算到达时间）
            meal_start_minutes = max(estimated_arrival_minutes + 5, meal_window_start)
            if meal_start_minutes >= meal_window_end:
                # 即使是最近的估算也无法在用餐时段内，跳过
                continue
            
            meal_end_minutes = min(meal_start_minutes + 90, meal_window_end)
            meal_start = PlanningValidators.minutes_to_time(meal_start_minutes)
            meal_end = PlanningValidators.minutes_to_time(meal_end_minutes)
            
            # 检查营业时间是否与用餐时间兼容
            is_valid, error_msg = PlanningValidators.validate_opening_hours(
                restaurant, meal_start, meal_end, meal_type
            )
            if not is_valid:
                continue
            
            # 验证用餐时间是否合规
            if not PlanningValidators.validate_meal_time(meal_start, meal_end, meal_type):
                continue
            
            # 检查是否是用户要求的餐厅或类型
            is_required_restaurant = any(
                name == req or req in name or name in req 
                for req in required_restaurants
            )
            is_required_type = any(
                rt in cuisine or cuisine in rt 
                for rt in required_types
            )
            
            #  修改：根据预算情况分类存储
            if is_over_budget:
                # 超预算但其他条件符合的餐厅
                over_budget_candidates.append(restaurant)
            elif is_required_restaurant or is_required_type:
                priority_candidates.append(restaurant)
            else:
                normal_candidates.append(restaurant)
        
        # 优先返回用户要求的餐厅
        all_candidates = priority_candidates + normal_candidates
        
        #  新增：在预算紧张或强制步行模式下，按距离排序
        force_walk = self.constraints.get("force_walk_mode", False)
        if force_walk or (max_distance and max_distance <= 4.0):
            # 预算紧张，优先选择近距离餐厅
            all_candidates = sorted(all_candidates, key=lambda x: x.get('_distance', 999))
            if all_candidates and all_candidates[0].get('_distance'):
                print(f"      🚶 预算紧张模式，优先选择近距离餐厅（{all_candidates[0].get('_distance', 0):.1f}km）")
        
        if all_candidates:
            selected = all_candidates[0]
            distance_info = f", 距离:{selected.get('_distance', 0):.1f}km" if selected.get('_distance') else ""
            print(f"   ✅ 严格选择{meal_type}餐厅: {selected.get('name')} "
                  f"(价格:{selected.get('price')}元, "
                  f"类型:{selected.get('cuisine')}, "
                  f"营业:{selected.get('opentime')}-{selected.get('endtime')}{distance_info})")
            return selected
        
        #  新增：如果没有符合预算的餐厅，从超预算候选中选择最便宜的
        if over_budget_candidates:
            # 按价格排序，选择最便宜的
            over_budget_candidates = sorted(over_budget_candidates, key=lambda x: float(x.get('price', 999)))
            selected = over_budget_candidates[0]
            distance_info = f", 距离:{selected.get('_distance', 0):.1f}km" if selected.get('_distance') else ""
            print(f"   ⚠️ 预算不足，选择最便宜的{meal_type}餐厅: {selected.get('name')} "
                  f"(价格:{selected.get('price')}元/人×{people_number}人={float(selected.get('price', 0))*people_number:.0f}元, "
                  f"类型:{selected.get('cuisine')}, "
                  f"营业:{selected.get('opentime')}-{selected.get('endtime')}{distance_info})")
            return selected
        
        print(f"   ❌ 未找到符合所有约束的{meal_type}餐厅")
        return None
    
    def select_accommodation(self,
                           city: str,
                           current_location: str,
                           people_number: int,
                           nights: int,
                           used_accommodations: Set[str],
                           max_distance: float = 30.0,
                           accumulated_accommodation_cost: float = 0.0) -> Optional[Dict[str, Any]]:
        """严格选择住宿 - 在选择时验证所有约束
        
        Args:
            city: 城市
            current_location: 当前位置
            people_number: 人数
            nights: 住宿晚数
            used_accommodations: 已使用的酒店集合
            max_distance: 最大距离限制
        
        Returns:
            符合所有约束的酒店，如果没有则返回None
        """
        # 获取约束条件
        required_hotels = self.constraints.get("required_hotels", [])
        forbidden_hotels = self.constraints.get("forbidden_hotels", [])
        required_features = self.constraints.get("required_hotel_features", []).copy()  # 使用副本避免修改原始数据
        forbidden_features = self.constraints.get("forbidden_hotel_features", [])
        
        #  新增：特殊处理"单床房"/"双床房"（它们是numbed字段，不是特征）
        required_numbed = None
        if required_features:
            for feature in required_features[:]:  # 遍历副本
                if "单床" in feature or feature in ["单床房", "单人房", "单人间"]:
                    required_numbed = 1
                    required_features.remove(feature)
                    print(f"      🛏️ 检测到单床房要求，将验证 numbed=1")
                elif "双床" in feature or feature in ["双床房", "双人房", "双人间", "标准间"]:
                    required_numbed = 2
                    required_features.remove(feature)
                    print(f"      🛏️ 检测到双床房要求，将验证 numbed=2")
        
        # 搜索候选酒店
        candidates = self._search_accommodation_candidates(city, required_hotels, required_features)
        
        # 获取当前位置坐标
        current_coord = self.poi_api.search(city, current_location)
        if isinstance(current_coord, str):
            print(f"      ⚠️ 无法获取当前位置坐标: {current_location} (返回: {current_coord})")
            current_coord = None
        else:
            print(f"      ✅ 当前位置坐标: {current_location} = {current_coord}")
        
        # 按优先级排序候选酒店
        priority_candidates = []
        normal_candidates = []
        over_budget_candidates = []  #  新增：记录超预算但其他条件符合的酒店
        
        for hotel in candidates:
            name = hotel.get("name", "")
            features = hotel.get("featurehoteltype", "")
            price = float(hotel.get("price", 0))
            numbed = int(hotel.get("numbed", 1))
            
            #  调试：打印正在检查的酒店
            print(f"      🔍 检查候选酒店: {name} (特征:{features}, 价格:{price}, 床位:{numbed})")
            
            #  新增：检查床位数约束
            if required_numbed is not None and numbed != required_numbed:
                print(f"      🛏️ 跳过床位不符的酒店: {name} (床位:{numbed}, 要求:{required_numbed})")
                continue
            
            # 计算需要的房间数
            if numbed == 1:
                rooms = people_number
            else:
                rooms = max(1, (people_number + numbed - 1) // numbed)
            
            # 跳过禁止的酒店
            if any(fh in name or name in fh for fh in forbidden_hotels):
                continue
            
            # 检查必须的酒店特征
            if required_features:
                has_required_feature = any(
                    rf in features or features in rf 
                    for rf in required_features
                )
                if not has_required_feature:
                    #print(f"      跳过不符合特征要求的酒店: {name} (特征: {features}, 要求: {required_features})")
                    continue
            
            # 检查禁止的酒店特征
            if forbidden_features:
                has_forbidden_feature = any(
                    ff in features 
                    for ff in forbidden_features
                )
                if has_forbidden_feature:
                    continue
            
            #  关键修复：检查预算约束（考虑累计费用）
            this_cost = price * rooms * nights  # 本次住宿费用
            total_cost_after = accumulated_accommodation_cost + this_cost  # 累计总费用
            
            accommodation_budget = self.constraints.get("accommodation_budget", {})
            total_budget = accommodation_budget.get("total") if accommodation_budget else None
            
            is_over_budget = False
            if total_budget and total_cost_after > total_budget:
                is_over_budget = True
                #  不直接跳过，继续检查其他约束
            
            # 检查其他预算约束（每晚预算等）
            is_valid, error_msg = BudgetValidator.check_accommodation_budget(
                price, rooms, nights, self.constraints
            )
            if not is_valid:
                is_over_budget = True
                #  不直接跳过，继续检查其他约束
            
            # 检查距离和交通可达性
            if current_coord:
                hotel_coord = self.poi_api.search(city, name)
                if isinstance(hotel_coord, tuple):
                    is_valid, distance, error_msg = DistanceValidator.check_poi_distance(
                        current_coord, hotel_coord, max_distance
                    )
                    if not is_valid:
                        print(f"      ⚠️ 跳过距离不符的酒店: {name} (距离{distance:.2f}km, 限制{max_distance}km, 原因:{error_msg})")
                        continue
                    else:
                        print(f"      ✅ 距离检查通过: {name} (距离{distance:.2f}km)")
                    
                    #  新增：检查交通可达性（任何距离都需检查，特别是0.7-1.5km的gap）
                    if distance > 0.5:  #  从0.7降低到0.5，确保捕获所有可能有交通限制的距离
                        if not self._check_transport_reachability(city, current_location, name, distance, people_number):
                            print(f"      ⚠️ 跳过交通不可达的酒店: {name} (距离{distance:.2f}km)")
                            continue
                    
                    #  保存距离信息用于后续排序
                    hotel['_distance'] = distance
                else:
                    #  关键修复：如果无法获取酒店坐标，仍然允许选择该酒店
                    # （可能是新酒店或POI API未收录）
                    print(f"      ⚠️ 无法获取酒店坐标: {name}，跳过距离检查但保留候选")
            else:
                #  关键修复：如果无法获取当前位置坐标，仍然允许选择酒店
                # （比如从机场/火车站出发时，可能找不到坐标）
                print(f"      ⚠️ 无法获取当前位置坐标 ({current_location})，跳过距离检查")
            
            # 检查是否是用户要求的酒店
            is_required = any(
                name == req or req in name or name in req 
                for req in required_hotels
            )
            
            #  修改：根据预算情况分类存储
            hotel['_rooms'] = rooms  # 保存房间数用于后续显示
            hotel['_this_cost'] = this_cost  # 保存本次费用
            
            if is_over_budget:
                # 超预算但其他条件符合的酒店
                over_budget_candidates.append(hotel)
            elif is_required:
                priority_candidates.append(hotel)
            else:
                normal_candidates.append(hotel)
        
        # 优先返回用户要求的酒店
        all_candidates = priority_candidates + normal_candidates
        
        #  新增：在预算紧张或强制步行模式下，优先选择近距离酒店
        force_walk = self.constraints.get("force_walk_mode", False)
        if force_walk or (max_distance and max_distance <= 4.0):
            # 预算紧张，优先选择近距离酒店（避免第2天活动范围受限）
            all_candidates = sorted(all_candidates, key=lambda x: x.get('_distance', 999))
            if all_candidates and all_candidates[0].get('_distance'):
                print(f"      🚶 预算紧张模式，优先选择近距离酒店（{all_candidates[0].get('_distance', 0):.1f}km），便于第2天活动")
        
        if all_candidates:
            selected = all_candidates[0]
            distance_info = f", 距离:{selected.get('_distance', 0):.1f}km" if selected.get('_distance') else ""
            print(f"   ✅ 严格选择酒店: {selected.get('name')} "
                  f"(价格:{selected.get('price')}元/晚, "
                  f"床位:{selected.get('numbed')}, "
                  f"特征:{selected.get('featurehoteltype')}{distance_info})")
            return selected
        
        #  新增：如果没有符合预算的酒店，从超预算候选中选择最便宜的
        if over_budget_candidates:
            # 按总费用排序，选择最便宜的
            over_budget_candidates = sorted(over_budget_candidates, key=lambda x: x.get('_this_cost', 999999))
            selected = over_budget_candidates[0]
            distance_info = f", 距离:{selected.get('_distance', 0):.1f}km" if selected.get('_distance') else ""
            total_cost = selected.get('_this_cost', 0)
            rooms = selected.get('_rooms', 1)
            print(f"   ⚠️ 预算不足，选择最便宜的酒店: {selected.get('name')} "
                  f"(价格:{selected.get('price')}元/晚×{rooms}间×{nights}晚={total_cost:.0f}元, "
                  f"床位:{selected.get('numbed')}, "
                  f"特征:{selected.get('featurehoteltype')}{distance_info})")
            return selected
        
        print(f"   ❌ 未找到符合所有约束的酒店")
        return None
    
    def _search_attraction_candidates(self, city: str, required_attractions: List[str]) -> List[Dict[str, Any]]:
        """搜索景点候选"""
        candidates = []
        seen_names = set()
        
        #  关键修复：优先使用预先准备好的景点列表（已过滤）
        if 'attractions' in self.prepared_data:
            prepared_attractions = self.prepared_data['attractions']
            
            #  关键修复：先添加用户要求的景点，按精确匹配 > 模糊匹配 > 类型匹配排序
            if required_attractions:
                # 第一轮：精确匹配景点名称
                for required in required_attractions:
                    for attr in prepared_attractions:
                        name = attr.get("name", "")
                        # 精确匹配（完全相等）
                        if name == required and name not in seen_names:
                            candidates.append(attr)
                            seen_names.add(name)
                            print(f"      ✅ 从预准备列表精确匹配景点名称: {name}")
                
                # 第二轮：模糊匹配景点名称（包含关系）
                for required in required_attractions:
                    for attr in prepared_attractions:
                        name = attr.get("name", "")
                        # 模糊匹配（包含但不完全相等）
                        if (required in name or name in required) and name != required and name not in seen_names:
                            candidates.append(attr)
                            seen_names.add(name)
                            print(f"      ✅ 从预准备列表模糊匹配景点名称: {name} (要求: {required})")
                
                #  新增：第三轮：匹配景点类型（关键修复！）
                for required in required_attractions:
                    for attr in prepared_attractions:
                        name = attr.get("name", "")
                        attr_type = attr.get("type", "")
                        # 类型匹配
                        if attr_type == required and name not in seen_names:
                            candidates.append(attr)
                            seen_names.add(name)
                            print(f"      ✅ 从预准备列表匹配景点类型: {name} (类型: {attr_type})")
            
            #  关键修复：补充一般景点时，只从预准备列表中添加（已过滤）
            for attr in prepared_attractions:
                name = attr.get("name", "")
                if name and name not in seen_names:
                    candidates.append(attr)
                    seen_names.add(name)
                    if len(candidates) >= 100:
                        break
            
            return candidates
        
        #  如果没有预准备数据，回退到RAG搜索（保持兼容性）
        # 先搜索用户要求的景点
        if required_attractions:
            for required in required_attractions:
                results = self.rag_retriever.search_attractions(required, city, top_k=20)
                for attr in results:
                    name = attr.get("name", "")
                    if name and name not in seen_names:
                        candidates.append(attr)
                        seen_names.add(name)
        
        # 补充一般景点
        general_results = self.rag_retriever.search_attractions(f"{city}热门景点", city, top_k=50)
        for attr in general_results:
            name = attr.get("name", "")
            if name and name not in seen_names:
                candidates.append(attr)
                seen_names.add(name)
                if len(candidates) >= 100:
                    break
        
        return candidates
    
    def _search_restaurant_candidates(self, city: str, 
                                     required_restaurants: List[str],
                                     required_types: List[str]) -> List[Dict[str, Any]]:
        """搜索餐厅候选"""
        candidates = []
        seen_names = set()
        
        #  关键修复：优先使用预先准备好的餐厅列表（精确匹配）
        if 'restaurants' in self.prepared_data:
            prepared_restaurants = self.prepared_data['restaurants']
            
            # 先添加用户要求的餐厅（从预准备列表中精确匹配）
            if required_restaurants:
                for required in required_restaurants:
                    for rest in prepared_restaurants:
                        name = rest.get("name", "")
                        # 精确匹配或包含关系
                        if (name == required or 
                            required in name or 
                            name in required or
                            required.replace('(', '').replace(')', '') in name.replace('(', '').replace(')', '')):
                            if name not in seen_names:
                                candidates.append(rest)
                                seen_names.add(name)
                                print(f"      ✅ 从预准备列表精确匹配餐厅: {name}")
                                break
        
        # 如果预准备列表中没找到，再用RAG搜索
        if required_restaurants:
            for required in required_restaurants:
                if not any(required in name or name in required for name in seen_names):
                    results = self.rag_retriever.search_restaurants(required, city, top_k=20)
                    for rest in results:
                        name = rest.get("name", "")
                        if name and name not in seen_names:
                            candidates.append(rest)
                            seen_names.add(name)
        
        # 搜索用户要求的餐厅类型
        if required_types:
            for req_type in required_types:
                results = self.rag_retriever.search_restaurants(f"{city} {req_type}", city, top_k=30)
                for rest in results:
                    name = rest.get("name", "")
                    if name and name not in seen_names:
                        candidates.append(rest)
                        seen_names.add(name)
        
        # 补充一般餐厅
        general_results = self.rag_retriever.search_restaurants(f"{city}推荐餐厅", city, top_k=50)
        for rest in general_results:
            name = rest.get("name", "")
            if name and name not in seen_names:
                candidates.append(rest)
                seen_names.add(name)
                if len(candidates) >= 100:
                    break
        
        return candidates
    
    def _search_accommodation_candidates(self, city: str,
                                        required_hotels: List[str],
                                        required_features: List[str]) -> List[Dict[str, Any]]:
        """搜索住宿候选"""
        candidates = []
        seen_names = set()
        
        #  关键修复：优先使用预先准备好的酒店列表（已经过滤了床位约束）
        if 'accommodations' in self.prepared_data:
            prepared_hotels = self.prepared_data['accommodations']
            print(f"      🔍 使用预准备的酒店列表: {len(prepared_hotels)}个")
            
            #  调试：打印前3个酒店的床位信息
            for i, hotel in enumerate(prepared_hotels[:3]):
                print(f"         {i+1}. {hotel.get('name', '?')} (床位:{hotel.get('numbed', '?')}, 价格:{hotel.get('price', '?')})")
            
            #  新增：直接使用所有预准备的酒店（它们已经过滤了床位和预算约束）
            for hotel in prepared_hotels:
                name = hotel.get("name", "")
                if name and name not in seen_names:
                    candidates.append(hotel)
                    seen_names.add(name)
            
            print(f"      ✅ 从预准备列表添加了 {len(candidates)} 个酒店")
            
            # 如果预准备列表已有足够酒店，直接返回
            if len(candidates) >= 5:
                return candidates
        
        #  如果预准备列表中没有或不够，再用RAG搜索补充
        print(f"      ⚠️ 预准备列表酒店不足，使用RAG搜索补充...")
        
        if required_hotels:
            for required in required_hotels:
                if not any(required in name or name in required for name in seen_names):
                    results = self.rag_retriever.search_accommodations(required, city, top_k=20)
                    for hotel in results:
                        name = hotel.get("name", "")
                        if name and name not in seen_names:
                            candidates.append(hotel)
                            seen_names.add(name)
        
        # 搜索用户要求特征的酒店
        if required_features:
            for feature in required_features:
                results = self.rag_retriever.search_accommodations(f"{city} {feature} 酒店", city, top_k=20)
                for hotel in results:
                    name = hotel.get("name", "")
                    if name and name not in seen_names:
                        candidates.append(hotel)
                        seen_names.add(name)
        
        # 补充一般酒店（仅在预准备列表为空时）
        if not self.prepared_data.get('accommodations'):
            general_results = self.rag_retriever.search_accommodations(f"{city}酒店", city, top_k=30)
            for hotel in general_results:
                name = hotel.get("name", "")
                if name and name not in seen_names:
                    candidates.append(hotel)
                    seen_names.add(name)
                    if len(candidates) >= 50:
                        break
        
        return candidates
    
    def _check_transport_reachability(self, city: str, start_location: str, end_location: str, 
                                      distance: float, people_number: int) -> bool:
        """检查是否能用允许的交通方式到达目标位置
        
        Args:
            city: 城市
            start_location: 起点
            end_location: 终点
            distance: 距离（km）
            people_number: 人数
        
        Returns:
            True表示可达，False表示不可达
        """
        # 如果没有交通生成器，默认认为可达
        if not self.transport_generator:
            return True
        
        # 获取交通约束
        forbidden_modes = self.constraints.get("forbidden_innercity_transport_modes", [])
        
        # 如果没有禁止任何交通方式，默认可达
        if not forbidden_modes:
            return True
        
        # 判断在给定距离下，允许的交通方式是否足够
        # 步行：<= 2km
        # 地铁：1.5km <= distance <= 20km（地铁需要最小距离，且覆盖范围有限）
        # 出租车：任意距离
        
        can_walk = "walk" not in forbidden_modes and distance <= 2.0
        can_metro = "metro" not in forbidden_modes and 1.5 <= distance <= 20.0  #  地铁需要最小距离
        can_taxi = "taxi" not in forbidden_modes
        
        # 如果有任何一种方式可达，就返回True
        if can_walk or can_metro or can_taxi:
            return True
        
        #  特殊情况处理
        # 1. 距离>20km且禁止taxi，则不可达
        if distance > 20.0 and "taxi" in forbidden_modes:
            return False
        
        # 2. 距离在2-20km之间，但禁止metro，也不可达
        if 2.0 < distance <= 20.0 and "metro" in forbidden_modes:
            return False
        
        # 3.  新增：距离在0.5-1.5km之间（太近无法用metro，太远可能无法walk），如果walk和taxi都禁止，则不可达
        if 0.5 < distance < 1.5:
            if "walk" in forbidden_modes and "taxi" in forbidden_modes:
                return False
        
        return True
