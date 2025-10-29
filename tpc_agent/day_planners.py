"""天规划器 - 使用策略模式拆分第1天/中间天/最后一天的规划逻辑"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from .planning_context import PlanningContext
from .planning_validators import PlanningValidators
from .utils import TimeUtils


class DayPlannerBase(ABC):
    """天规划器基类"""
    
    def __init__(self, context: PlanningContext):
        self.ctx = context
    
    @abstractmethod
    def plan(self, daily_plan: Dict[str, Any]) -> List[Dict[str, Any]]:
        """规划当天活动
        
        Args:
            daily_plan: 当天的规划要求（时间窗口、必需活动等）
        
        Returns:
            活动列表
        """
        pass
    
    def _generate_transport(self, start: str, end: str, start_time: str, 
                           allow_long_distance: bool = False,
                           for_required_attraction: bool = False) -> List[Dict[str, Any]]:
        """生成交通路径的统一接口"""
        return self.ctx.transport_generator.generate_transport_path(
            city=self.ctx.target_city,
            start_location=start,
            end_location=end,
            start_time=start_time,
            people_number=self.ctx.people_number,
            allow_long_distance=allow_long_distance,
            for_required_attraction=for_required_attraction
        )
    
    def _calculate_transport_arrival_time(self, transport_path: List[Dict]) -> str:
        """计算交通到达时间"""
        if not transport_path:
            return "09:00"
        return self.ctx.transport_generator.calculate_transport_arrival_time(transport_path)
    
    def _check_restaurant_opening_time(self, restaurant: Dict, meal_start: str) -> str:
        """检查并调整用餐时间以符合餐厅营业时间"""
        restaurant_open_time = restaurant.get("opentime", "00:00")
        open_minutes = TimeUtils.to_minutes(restaurant_open_time)
        meal_start_minutes = TimeUtils.to_minutes(meal_start)
        
        if meal_start_minutes < open_minutes:
            print(f"      🕐 调整用餐时间以符合餐厅营业时间: {meal_start} → {restaurant_open_time}")
            return restaurant_open_time
        return meal_start


class FirstDayPlanner(DayPlannerBase):
    """第1天规划器 - 处理到达日的特殊逻辑"""
    
    def plan(self, daily_plan: Dict[str, Any]) -> List[Dict[str, Any]]:
        """规划第1天活动：去程交通 + 可选活动 + 住宿"""
        activities = []
        
        # 1. 添加去程交通
        outbound = self.ctx.transport_boundaries["outbound_transport"]
        activities.append(self._create_outbound_activity(outbound))
        
        current_location = outbound["end"]
        current_time = outbound["end_time"]
        arrival_hour = int(current_time.split(":")[0])
        
        print(f"      🚄 第1天到达: {current_location} at {current_time}")
        
        # 2. 根据规划要求安排活动
        required_activities = daily_plan.get("required_activities", [])
        print(f"      📋 第1天规划要求: {required_activities}")
        
        # 安排景点（如果规划要求）
        if "attraction" in required_activities:
            attraction_activity = self._plan_attraction(
                current_location, current_time, 
                daily_plan.get("time_window", {})
            )
            if attraction_activity:
                activities.append(attraction_activity)
                current_location = attraction_activity["position"]
                current_time = attraction_activity["end_time"]
        
        # 安排午餐（如果需要）
        if "lunch" in required_activities or (self.ctx.days <= 2 and arrival_hour <= 13):
            lunch_activity = self._plan_meal(current_location, current_time, "lunch")
            if lunch_activity:
                activities.append(lunch_activity)
                current_location = lunch_activity["position"]
                current_time = lunch_activity["end_time"]
        
        # 3. 安排住宿（多天旅行必须）
        if self.ctx.days > 1:
            accommodation_activity = self._plan_accommodation(
                current_location, current_time, 
                max_distance=100.0  # 第1天允许较远距离找酒店
            )
            if accommodation_activity:
                activities.append(accommodation_activity)
                # 更新累计费用
                self.ctx.accumulated_costs.accommodation += accommodation_activity["cost"]
        
        print(f"      ✅ 第1天活动规划完成: {len(activities)}个活动")
        return activities
    
    def _create_outbound_activity(self, outbound: Dict) -> Dict[str, Any]:
        """创建去程交通活动"""
        transport_type = outbound.get("type", "train")
        activity = {
            "type": transport_type,
            "position": outbound["end"],
            "start": outbound["start"],
            "end": outbound["end"],
            "start_time": outbound["start_time"],
            "end_time": outbound["end_time"],
            "price": outbound["price"],
            "cost": outbound["price"] * self.ctx.people_number,
            "tickets": self.ctx.people_number,
            "transports": []
        }
        
        if transport_type == "airplane":
            activity["FlightID"] = outbound.get("FlightID", "未知")
        else:
            activity["TrainID"] = outbound.get("TrainID", "未知")
        
        return activity
    
    def _plan_attraction(self, location: str, time: str, time_window: Dict) -> Optional[Dict]:
        """规划景点活动"""
        start_time = time_window.get("start", time)
        end_time = time_window.get("end", "23:59")
        
        selected = self.ctx.poi_selector.select_attraction(
            city=self.ctx.target_city,
            current_location=location,
            time_window=(start_time, end_time),
            people_number=self.ctx.people_number,
            used_attractions=self.ctx.used_pois.attractions,
            max_distance=self.ctx.get_max_distance()
        )
        
        if not selected:
            return None
        
        name = selected["name"]
        self.ctx.used_pois.add_attraction(name)
        
        # 生成交通
        is_required = selected.get('_is_required_exact_match', False)
        transport_path = self._generate_transport(
            location, name, time, for_required_attraction=is_required
        )
        
        # 计算活动时间
        arrival_minutes = PlanningValidators.time_to_minutes(
            self._calculate_transport_arrival_time(transport_path)
        )
        open_minutes = PlanningValidators.time_to_minutes(selected.get("opentime", "09:00"))
        close_minutes = PlanningValidators.time_to_minutes(selected.get("endtime", "17:00"))
        end_time_minutes = PlanningValidators.time_to_minutes(end_time)
        
        start_minutes = max(arrival_minutes + 5, open_minutes)
        end_minutes = min(start_minutes + 120, close_minutes, end_time_minutes)
        
        available_time = end_minutes - start_minutes
        
        # 检查时间是否充足
        required_attractions = self.ctx.constraints.get("required_attraction_names", [])
        is_required_attraction = name in required_attractions
        
        if available_time < 5:
            self.ctx.used_pois.attractions.discard(name)
            print(f"      ⚠️ 景点{name}时间极度不足（{available_time}分钟），未添加")
            return None
        elif available_time < 30 and not is_required_attraction:
            self.ctx.used_pois.attractions.discard(name)
            print(f"      ⚠️ 景点{name}时间不足（{available_time}分钟），未添加")
            return None
        
        if is_required_attraction and available_time < 30:
            print(f"      ⚠️ 用户必须景点{name}时间紧张（{available_time}分钟），仍然安排")
        
        activity_start = PlanningValidators.minutes_to_time(start_minutes)
        activity_end = PlanningValidators.minutes_to_time(end_minutes)
        
        print(f"      ✅ 第1天景点: {name} ({activity_start}-{activity_end})")
        
        return {
            "type": "attraction",
            "position": name,
            "start_time": activity_start,
            "end_time": activity_end,
            "price": float(selected.get("price", 0)),
            "cost": float(selected.get("price", 0)) * self.ctx.people_number,
            "tickets": self.ctx.people_number,
            "transports": transport_path
        }
    
    def _plan_meal(self, location: str, time: str, meal_type: str) -> Optional[Dict]:
        """规划用餐活动"""
        selected = self.ctx.poi_selector.select_restaurant(
            city=self.ctx.target_city,
            current_location=location,
            meal_type=meal_type,
            arrival_time=time,
            people_number=self.ctx.people_number,
            used_restaurants=self.ctx.used_pois.restaurants
        )
        
        if not selected:
            return None
        
        name = selected["name"]
        self.ctx.used_pois.add_restaurant(name)
        
        # 生成交通
        transport_path = self._generate_transport(location, name, time)
        
        # 计算用餐时间
        arrival_time = self._calculate_transport_arrival_time(transport_path)
        meal_start, meal_end = PlanningValidators.calculate_optimal_meal_time(
            arrival_time, meal_type
        )
        
        # 检查餐厅营业时间
        meal_start = self._check_restaurant_opening_time(selected, meal_start)
        meal_start_minutes = PlanningValidators.time_to_minutes(meal_start)
        meal_end = PlanningValidators.minutes_to_time(meal_start_minutes + 90)
        
        print(f"      ✅ 第1天{meal_type}: {name} ({meal_start}-{meal_end})")
        
        return {
            "type": meal_type,
            "position": name,
            "start_time": meal_start,
            "end_time": meal_end,
            "price": float(selected.get("price", 100)),
            "cost": float(selected.get("price", 100)) * self.ctx.people_number,
            "tickets": self.ctx.people_number,
            "transports": transport_path
        }
    
    def _plan_accommodation(self, location: str, time: str, max_distance: float = 30.0) -> Optional[Dict]:
        """规划住宿活动"""
        selected = self.ctx.poi_selector.select_accommodation(
            city=self.ctx.target_city,
            current_location=location,
            people_number=self.ctx.people_number,
            nights=1,
            used_accommodations=self.ctx.used_pois.accommodations,
            max_distance=max_distance,
            accumulated_accommodation_cost=self.ctx.accumulated_costs.accommodation
        )
        
        if not selected:
            return None
        
        name = selected["name"]
        price = float(selected.get("price", 300))
        numbed = int(selected.get("numbed", 1))
        
        # 计算房间数
        rooms = self.ctx.people_number if numbed == 1 else max(1, (self.ctx.people_number + numbed - 1) // numbed)
        
        # 生成交通（第1天允许长距离）
        transport_path = self._generate_transport(location, name, time, allow_long_distance=True)
        
        # 计算入住时间
        arrival_minutes = PlanningValidators.time_to_minutes(
            self._calculate_transport_arrival_time(transport_path)
        )
        checkin_minutes = max(arrival_minutes + 5, 20 * 60)  # 不早于20:00
        checkin_time = PlanningValidators.minutes_to_time(checkin_minutes)
        checkout_time = PlanningValidators.minutes_to_time(checkin_minutes + 30)
        
        print(f"      ✅ 第1天住宿: {name} ({checkin_time}-{checkout_time}, {rooms}间)")
        
        return {
            "type": "accommodation",
            "position": name,
            "start_time": checkin_time,
            "end_time": checkout_time,
            "price": price,
            "cost": price * rooms,
            "room_type": numbed,
            "rooms": rooms,
            "transports": transport_path
        }


class MiddleDayPlanner(DayPlannerBase):
    """中间天规划器 - 处理完整的一天活动"""
    
    def plan(self, daily_plan: Dict[str, Any]) -> List[Dict[str, Any]]:
        """规划中间天活动：上午景点 + 午餐 + 下午景点 + 晚餐 + 住宿"""
        activities = []
        current_location = self.ctx.current_location or "默认酒店"
        current_time = "09:00"
        
        print(f"      📅 开始规划中间天活动")
        print(f"      📍 起始位置: {current_location}, 起始时间: {current_time}")
        
        # 1. 上午景点
        morning_activity = self._plan_time_slot_attraction(
            current_location, current_time, ("09:00", "11:30"), "上午"
        )
        if morning_activity:
            activities.append(morning_activity)
            current_location = morning_activity["position"]
            current_time = morning_activity["end_time"]
        
        # 2. 午餐
        lunch_activity = self._plan_meal(current_location, current_time, "lunch")
        if lunch_activity:
            activities.append(lunch_activity)
            current_location = lunch_activity["position"]
            current_time = lunch_activity["end_time"]
        
        # 3. 下午景点
        afternoon_activity = self._plan_time_slot_attraction(
            current_location, current_time, (current_time, "17:00"), "下午"
        )
        if afternoon_activity:
            activities.append(afternoon_activity)
            current_location = afternoon_activity["position"]
            current_time = afternoon_activity["end_time"]
        
        # 4. 晚餐
        dinner_activity = self._plan_meal(current_location, current_time, "dinner")
        if dinner_activity:
            activities.append(dinner_activity)
            current_location = dinner_activity["position"]
            current_time = dinner_activity["end_time"]
        
        # 5. 住宿
        accommodation_activity = self._plan_accommodation(current_location, current_time)
        if accommodation_activity:
            activities.append(accommodation_activity)
            # 更新累计费用
            self.ctx.accumulated_costs.accommodation += accommodation_activity["cost"]
        
        print(f"      ✅ 中间天活动规划完成: {len(activities)}个活动")
        return activities
    
    def _plan_time_slot_attraction(self, location: str, time: str, 
                                   time_window: tuple, slot_name: str) -> Optional[Dict]:
        """规划指定时段的景点"""
        selected = self.ctx.poi_selector.select_attraction(
            city=self.ctx.target_city,
            current_location=location,
            time_window=time_window,
            people_number=self.ctx.people_number,
            used_attractions=self.ctx.used_pois.attractions,
            max_distance=self.ctx.get_max_distance()
        )
        
        if not selected:
            return None
        
        name = selected["name"]
        self.ctx.used_pois.add_attraction(name)
        
        # 生成交通
        is_required = selected.get('_is_required_exact_match', False)
        transport_path = self._generate_transport(
            location, name, time, for_required_attraction=is_required
        )
        
        # 计算活动时间
        arrival_minutes = PlanningValidators.time_to_minutes(
            self._calculate_transport_arrival_time(transport_path)
        )
        open_minutes = PlanningValidators.time_to_minutes(selected.get("opentime", "09:00"))
        close_minutes = PlanningValidators.time_to_minutes(selected.get("endtime", "17:00"))
        window_end_minutes = PlanningValidators.time_to_minutes(time_window[1])
        
        start_minutes = max(arrival_minutes + 5, open_minutes)
        end_minutes = min(start_minutes + 120, close_minutes, window_end_minutes)
        
        activity_start = PlanningValidators.minutes_to_time(start_minutes)
        activity_end = PlanningValidators.minutes_to_time(end_minutes)
        
        print(f"      ✅ {slot_name}景点: {name} ({activity_start}-{activity_end})")
        
        return {
            "type": "attraction",
            "position": name,
            "start_time": activity_start,
            "end_time": activity_end,
            "price": float(selected.get("price", 0)),
            "cost": float(selected.get("price", 0)) * self.ctx.people_number,
            "tickets": self.ctx.people_number,
            "transports": transport_path
        }
    
    def _plan_meal(self, location: str, time: str, meal_type: str) -> Optional[Dict]:
        """规划用餐活动（与FirstDayPlanner相同）"""
        selected = self.ctx.poi_selector.select_restaurant(
            city=self.ctx.target_city,
            current_location=location,
            meal_type=meal_type,
            arrival_time=time,
            people_number=self.ctx.people_number,
            used_restaurants=self.ctx.used_pois.restaurants
        )
        
        if not selected:
            return None
        
        name = selected["name"]
        self.ctx.used_pois.add_restaurant(name)
        
        transport_path = self._generate_transport(location, name, time)
        arrival_time = self._calculate_transport_arrival_time(transport_path)
        meal_start, meal_end = PlanningValidators.calculate_optimal_meal_time(arrival_time, meal_type)
        
        # 检查餐厅营业时间
        meal_start = self._check_restaurant_opening_time(selected, meal_start)
        meal_start_minutes = PlanningValidators.time_to_minutes(meal_start)
        meal_end = PlanningValidators.minutes_to_time(meal_start_minutes + 90)
        
        print(f"      ✅ {meal_type}: {name} ({meal_start}-{meal_end})")
        
        return {
            "type": meal_type,
            "position": name,
            "start_time": meal_start,
            "end_time": meal_end,
            "price": float(selected.get("price", 100)),
            "cost": float(selected.get("price", 100)) * self.ctx.people_number,
            "tickets": self.ctx.people_number,
            "transports": transport_path
        }
    
    def _plan_accommodation(self, location: str, time: str) -> Optional[Dict]:
        """规划住宿活动（与FirstDayPlanner类似）"""
        selected = self.ctx.poi_selector.select_accommodation(
            city=self.ctx.target_city,
            current_location=location,
            people_number=self.ctx.people_number,
            nights=1,
            used_accommodations=self.ctx.used_pois.accommodations,
            accumulated_accommodation_cost=self.ctx.accumulated_costs.accommodation
        )
        
        if not selected:
            return None
        
        name = selected["name"]
        price = float(selected.get("price", 300))
        numbed = int(selected.get("numbed", 1))
        
        rooms = self.ctx.people_number if numbed == 1 else max(1, (self.ctx.people_number + numbed - 1) // numbed)
        
        transport_path = self._generate_transport(location, name, time)
        
        arrival_minutes = PlanningValidators.time_to_minutes(
            self._calculate_transport_arrival_time(transport_path)
        )
        checkin_minutes = max(arrival_minutes + 5, 20 * 60)
        checkin_time = PlanningValidators.minutes_to_time(checkin_minutes)
        checkout_time = PlanningValidators.minutes_to_time(checkin_minutes + 30)
        
        print(f"      ✅ 住宿: {name} ({checkin_time}-{checkout_time}, {rooms}间)")
        
        return {
            "type": "accommodation",
            "position": name,
            "start_time": checkin_time,
            "end_time": checkout_time,
            "price": price,
            "cost": price * rooms,
            "room_type": numbed,
            "rooms": rooms,
            "transports": transport_path
        }


class LastDayPlanner(DayPlannerBase):
    """最后一天规划器 - 处理离开日的特殊逻辑（最复杂）"""
    
    def plan(self, daily_plan: Dict[str, Any]) -> List[Dict[str, Any]]:
        """规划最后一天活动：可选景点/午餐 + 返程交通"""
        activities = []
        current_location = self.ctx.current_location or "酒店"
        current_time = "08:00"
        
        return_transport = self.ctx.transport_boundaries["return_transport"]
        train_departure_time = return_transport["start_time"]
        train_departure_minutes = PlanningValidators.time_to_minutes(train_departure_time)
        
        print(f"      🚂 最后一天出发时间: {train_departure_time}")
        print(f"      📍 起始位置: {current_location}")
        
        required_activities = daily_plan.get("required_activities", [])
        print(f"      📋 最后一天规划要求: {required_activities}")
        
        # 如果是早班次且不要求活动，直接返程
        if not required_activities:
            print(f"      ⏰ 早班次，时间不足，直接安排返程交通")
            activities.append(self._create_return_activity(current_location, return_transport))
            return activities
        
        # 计算必须到达车站的时间
        arrive_station_minutes = max(0, train_departure_minutes - 30)
        
        # 规划景点（如果要求且时间允许）
        attraction_count = 0
        lunch_scheduled = False
        
        if "attraction" in required_activities:
            attraction_count, lunch_scheduled, current_location, current_time = \
                self._plan_attractions_with_lunch(
                    current_location, current_time,
                    arrive_station_minutes, required_activities,
                    activities
                )
        
        # 规划午餐（如果还没安排且要求）
        if "lunch" in required_activities and not lunch_scheduled:
            lunch_activity = self._plan_final_lunch(
                current_location, current_time, arrive_station_minutes
            )
            if lunch_activity:
                activities.append(lunch_activity)
                current_location = lunch_activity["position"]
                current_time = lunch_activity["end_time"]
        
        # 添加返程交通
        activities.append(self._create_return_activity(current_location, return_transport))
        
        print(f"      ✅ 最后一天活动规划完成: {len(activities)}个活动")
        return activities
    
    def _plan_attractions_with_lunch(self, location: str, time: str,
                                    arrive_station_minutes: int,
                                    required_activities: List[str],
                                    activities: List[Dict]) -> tuple:
        """规划景点并在适当时间插入午餐"""
        current_location = location
        current_time = time
        attraction_count = 0
        lunch_scheduled = False
        max_attractions = 5
        
        # 计算可用时间
        required_attractions = self.ctx.constraints.get("required_attraction_names", [])
        num_required = len(required_attractions)
        
        # 动态调整预留时间
        time_buffer = 60 if num_required > 0 else 90
        available_start = PlanningValidators.time_to_minutes(current_time)
        available_end = arrive_station_minutes - time_buffer
        
        print(f"      🎯 可用时间窗口: {current_time} - {PlanningValidators.minutes_to_time(available_end)}")
        
        while attraction_count < max_attractions:
            current_time_minutes = PlanningValidators.time_to_minutes(current_time)
            remaining_time = available_end - current_time_minutes
            
            # 检查是否需要插入午餐
            if "lunch" in required_activities and not lunch_scheduled:
                lunch_time_start = 10 * 60 + 30  # 10:30
                lunch_time_end = 13 * 60 + 30    # 13:30
                
                if lunch_time_start <= current_time_minutes <= lunch_time_end:
                    min_lunch_time = 50 if (num_required - attraction_count) > 0 else 90
                    time_until_departure = arrive_station_minutes - current_time_minutes
                    
                    if time_until_departure >= min_lunch_time:
                        lunch_activity = self._plan_lunch_between_attractions(
                            current_location, current_time, 
                            num_required - attraction_count
                        )
                        if lunch_activity:
                            activities.append(lunch_activity)
                            current_location = lunch_activity["position"]
                            current_time = lunch_activity["end_time"]
                            lunch_scheduled = True
                            print(f"      ✅ 插入午餐: {lunch_activity['position']}")
                            continue
            
            # 检查是否还有足够时间安排景点
            dynamic_min_time = 15 if (num_required - attraction_count) > 0 else 45
            if remaining_time < dynamic_min_time:
                break
            
            # 选择并添加景点
            attraction_activity = self._plan_last_day_attraction(
                current_location, current_time, available_end
            )
            
            if not attraction_activity:
                break
            
            activities.append(attraction_activity)
            current_location = attraction_activity["position"]
            current_time = attraction_activity["end_time"]
            attraction_count += 1
            print(f"      ✅ 最后一天景点{attraction_count}: {attraction_activity['position']}")
        
        return attraction_count, lunch_scheduled, current_location, current_time
    
    def _plan_last_day_attraction(self, location: str, time: str, 
                                  available_end: int) -> Optional[Dict]:
        """规划最后一天的景点"""
        time_window = (time, PlanningValidators.minutes_to_time(available_end))
        
        selected = self.ctx.poi_selector.select_attraction(
            city=self.ctx.target_city,
            current_location=location,
            time_window=time_window,
            people_number=self.ctx.people_number,
            used_attractions=self.ctx.used_pois.attractions,
            max_distance=self.ctx.get_max_distance()
        )
        
        if not selected:
            return None
        
        name = selected["name"]
        self.ctx.used_pois.add_attraction(name)
        
        is_required = selected.get('_is_required_exact_match', False)
        transport_path = self._generate_transport(location, name, time, for_required_attraction=is_required)
        
        arrival_minutes = PlanningValidators.time_to_minutes(
            self._calculate_transport_arrival_time(transport_path)
        )
        open_minutes = PlanningValidators.time_to_minutes(selected.get("opentime", "09:00"))
        close_minutes = PlanningValidators.time_to_minutes(selected.get("endtime", "17:00"))
        
        start_minutes = max(arrival_minutes + 5, open_minutes)
        end_minutes = min(start_minutes + 90, close_minutes, available_end)
        
        available_time = end_minutes - start_minutes
        required_attractions = self.ctx.constraints.get("required_attraction_names", [])
        is_required_attraction = name in required_attractions
        
        if available_time < 30 and not is_required_attraction:
            self.ctx.used_pois.attractions.discard(name)
            return None
        
        if is_required_attraction and available_time < 30:
            end_minutes = min(start_minutes + 15, available_end)
            print(f"      ⚠️ 用户必须景点{name}时间紧张，安排最小时间: 15分钟")
        
        activity_start = PlanningValidators.minutes_to_time(start_minutes)
        activity_end = PlanningValidators.minutes_to_time(end_minutes)
        
        return {
            "type": "attraction",
            "position": name,
            "start_time": activity_start,
            "end_time": activity_end,
            "price": float(selected.get("price", 0)),
            "cost": float(selected.get("price", 0)) * self.ctx.people_number,
            "tickets": self.ctx.people_number,
            "transports": transport_path
        }
    
    def _plan_lunch_between_attractions(self, location: str, time: str, 
                                       remaining_required: int) -> Optional[Dict]:
        """在景点之间插入午餐（缩短时间为必须景点预留）"""
        selected = self.ctx.poi_selector.select_restaurant(
            city=self.ctx.target_city,
            current_location=location,
            meal_type="lunch",
            arrival_time=time,
            people_number=self.ctx.people_number,
            used_restaurants=self.ctx.used_pois.restaurants
        )
        
        if not selected:
            return None
        
        name = selected["name"]
        self.ctx.used_pois.add_restaurant(name)
        
        transport_path = self._generate_transport(location, name, time)
        arrival_time = self._calculate_transport_arrival_time(transport_path)
        arrival_minutes = PlanningValidators.time_to_minutes(arrival_time)
        
        # 动态调整午餐时长
        lunch_duration = 50 if remaining_required > 0 else 90
        
        lunch_window_start = 11 * 60
        lunch_start_minutes = max(arrival_minutes + 5, lunch_window_start)
        
        # 检查餐厅营业时间
        restaurant_open_time = selected.get("opentime", "00:00")
        open_minutes = PlanningValidators.time_to_minutes(restaurant_open_time)
        if lunch_start_minutes < open_minutes:
            lunch_start_minutes = open_minutes
        
        lunch_end_minutes = lunch_start_minutes + lunch_duration
        
        lunch_start = PlanningValidators.minutes_to_time(lunch_start_minutes)
        lunch_end = PlanningValidators.minutes_to_time(lunch_end_minutes)
        
        if remaining_required > 0:
            print(f"      🍽️ 缩短午餐至{lunch_duration}分钟，为{remaining_required}个必须景点预留时间")
        
        return {
            "type": "lunch",
            "position": name,
            "start_time": lunch_start,
            "end_time": lunch_end,
            "price": float(selected.get("price", 100)),
            "cost": float(selected.get("price", 100)) * self.ctx.people_number,
            "tickets": self.ctx.people_number,
            "transports": transport_path
        }
    
    def _plan_final_lunch(self, location: str, time: str, 
                         arrive_station_minutes: int) -> Optional[Dict]:
        """规划最后一天的最终午餐"""
        current_time_minutes = PlanningValidators.time_to_minutes(time)
        time_until_departure = arrive_station_minutes - current_time_minutes
        
        if time_until_departure < 90:
            print(f"      ⚠️ 时间不足（剩余{time_until_departure}分钟），跳过午餐")
            return None
        
        selected = self.ctx.poi_selector.select_restaurant(
            city=self.ctx.target_city,
            current_location=location,
            meal_type="lunch",
            arrival_time=time,
            people_number=self.ctx.people_number,
            used_restaurants=self.ctx.used_pois.restaurants
        )
        
        if not selected:
            print(f"      ❌ 未找到符合所有约束的午餐餐厅")
            return None
        
        name = selected["name"]
        self.ctx.used_pois.add_restaurant(name)
        
        transport_path = self._generate_transport(location, name, time)
        arrival_time = self._calculate_transport_arrival_time(transport_path)
        
        lunch_start, lunch_end = PlanningValidators.calculate_optimal_meal_time(arrival_time, "lunch")
        lunch_start_minutes = PlanningValidators.time_to_minutes(lunch_start)
        
        # 检查餐厅营业时间
        lunch_start = self._check_restaurant_opening_time(selected, lunch_start)
        lunch_start_minutes = PlanningValidators.time_to_minutes(lunch_start)
        lunch_end_minutes = lunch_start_minutes + 60
        
        # 确保不超过到站时间
        max_lunch_end = arrive_station_minutes - 30
        if lunch_end_minutes > max_lunch_end:
            if max_lunch_end >= 11 * 60 + 20:
                lunch_end_minutes = max_lunch_end
                lunch_duration = min(60, lunch_end_minutes - 11 * 60)
                lunch_start_minutes = max(lunch_start_minutes, lunch_end_minutes - lunch_duration)
            else:
                print(f"      ⚠️ 时间不足，跳过午餐")
                return None
        
        if lunch_start_minutes >= lunch_end_minutes:
            print(f"      ⚠️ 调整后时间仍不足，跳过午餐")
            return None
        
        lunch_start = PlanningValidators.minutes_to_time(lunch_start_minutes)
        lunch_end = PlanningValidators.minutes_to_time(lunch_end_minutes)
        
        print(f"      ✅ 最后一天午餐: {name} ({lunch_start}-{lunch_end})")
        
        return {
            "type": "lunch",
            "position": name,
            "start_time": lunch_start,
            "end_time": lunch_end,
            "price": float(selected.get("price", 100)),
            "cost": float(selected.get("price", 100)) * self.ctx.people_number,
            "tickets": self.ctx.people_number,
            "transports": transport_path
        }
    
    def _create_return_activity(self, location: str, return_transport: Dict) -> Dict[str, Any]:
        """创建返程交通活动"""
        station_position = return_transport["start"]
        train_departure_time = return_transport["start_time"]
        train_departure_minutes = PlanningValidators.time_to_minutes(train_departure_time)
        
        departure_time_minutes = max(0, train_departure_minutes - 90)
        departure_time = PlanningValidators.minutes_to_time(departure_time_minutes)
        
        train_transport_path = self._generate_transport(
            location, station_position, departure_time, allow_long_distance=True
        )
        
        return_transport_type = return_transport.get("type", "train")
        activity = {
            "type": return_transport_type,
            "position": return_transport["start"],
            "start": return_transport["start"],
            "end": return_transport["end"],
            "start_time": return_transport["start_time"],
            "end_time": return_transport["end_time"],
            "price": return_transport["price"],
            "cost": return_transport["price"] * self.ctx.people_number,
            "tickets": self.ctx.people_number,
            "transports": train_transport_path
        }
        
        if return_transport_type == "airplane":
            activity["FlightID"] = return_transport.get("FlightID", "未知")
        else:
            activity["TrainID"] = return_transport.get("TrainID", "未知")
        
        transport_id = return_transport.get('TrainID') or return_transport.get('FlightID', '未知')
        print(f"      ✅ 返程交通: {transport_id} ({return_transport['start_time']}-{return_transport['end_time']})")
        
        return activity

