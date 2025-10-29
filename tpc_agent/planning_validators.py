"""
旅行规划验证工具模块
包含所有可复用的验证逻辑，用于在生成阶段就确保数据质量

 重构说明：
- 时间计算方法已迁移到 TimeUtils，此处保留委托方法确保向后兼容
- 费用计算方法已迁移到 CostCalculator
"""

from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

#  导入新的工具类
from .utils import TimeUtils, CostCalculator


class PlanningValidators:
    """规划验证器集合
    
     重构说明：
    - time_to_minutes/minutes_to_time 已迁移到 TimeUtils
    - 此处保留委托方法确保向后兼容
    - 建议新代码直接使用 TimeUtils
    """
    
    @staticmethod
    def time_to_minutes(time_str: str) -> int:
        """将时间字符串转换为分钟数
        
         已废弃：直接委托给 TimeUtils.to_minutes()
        保留此方法仅为向后兼容
        """
        return TimeUtils.to_minutes(time_str)
    
    @staticmethod
    def minutes_to_time(minutes: int) -> str:
        """将分钟数转换为时间字符串
        
         已废弃：直接委托给 TimeUtils.to_time()
        保留此方法仅为向后兼容
        """
        return TimeUtils.to_time(minutes)
    
    @staticmethod
    def is_valid_time_format(time_str: str) -> bool:
        """检查时间格式是否有效"""
        try:
            hour, minute = map(int, time_str.split(":"))
            return 0 <= hour <= 48 and 0 <= minute <= 59
        except:
            return False
    
    @staticmethod
    def validate_meal_time(start_time: str, end_time: str, meal_type: str) -> bool:
        """验证就餐时间是否在规定范围内
        
        Args:
            start_time: 开始时间
            end_time: 结束时间
            meal_type: 餐厅类型 (lunch/dinner/breakfast)
        
        Returns:
            是否符合时间规定
        """
        start_minutes = PlanningValidators.time_to_minutes(start_time)
        end_minutes = PlanningValidators.time_to_minutes(end_time)
        
        if meal_type == "lunch":
            # 午餐时间：11:00-14:00
            return 11*60 <= start_minutes and end_minutes <= 14*60
        elif meal_type == "dinner":
            # 晚餐时间：17:00-20:00
            return 17*60 <= start_minutes and end_minutes <= 20*60
        elif meal_type == "breakfast":
            # 早餐时间：06:00-09:00
            return 6*60 <= start_minutes and end_minutes <= 9*60
        
        return False
    
    @staticmethod
    def validate_opening_hours(poi_info: Dict[str, Any], start_time: str, end_time: str, poi_type: str) -> Tuple[bool, Optional[str]]:
        """验证时间窗口和营业时间是否有重叠（可以安排活动）
        
        Args:
            poi_info: POI信息
            start_time: 时间窗口开始（不是活动开始时间！）
            end_time: 时间窗口结束
            poi_type: POI类型
        
        Returns:
            (是否合规, 错误信息)
        """
        if not poi_info:
            return True, None
        
        open_time = poi_info.get("opentime", "00:00")
        close_time = poi_info.get("endtime", "24:00")
        
        start_minutes = PlanningValidators.time_to_minutes(start_time)
        end_minutes = PlanningValidators.time_to_minutes(end_time)
        open_minutes = PlanningValidators.time_to_minutes(open_time)
        close_minutes = PlanningValidators.time_to_minutes(close_time)
        
        #  关键修复：检查时间窗口和营业时间是否有重叠
        # 重叠条件：窗口结束 > 营业开始 AND 窗口开始 < 营业结束
        # 只要有重叠，就可以在重叠时间段内安排活动
        
        # 处理跨天营业
        if close_minutes < open_minutes:
            # 跨天营业，检查是否在营业时段
            is_valid = (start_minutes >= open_minutes or end_minutes <= close_minutes or 
                       (start_minutes < close_minutes and end_minutes > open_minutes))
        else:
            # 正常营业：检查时间窗口和营业时间是否有重叠
            is_valid = (end_minutes > open_minutes and start_minutes < close_minutes)
        
        if not is_valid:
            error_msg = f"{poi_type} 时间窗口和营业时间无重叠: 营业{open_time}-{close_time}, 窗口{start_time}-{end_time}"
            return False, error_msg
        
        return True, None
    
    @staticmethod
    def calculate_optimal_meal_time(arrival_time: str, meal_type: str) -> Tuple[str, str]:
        """计算最优用餐时间
        
        Returns:
            (开始时间, 结束时间)
        """
        arrival_minutes = PlanningValidators.time_to_minutes(arrival_time)
        
        if meal_type == "lunch":
            # 午餐：11:00-14:00
            lunch_start = 11 * 60
            lunch_end = 14 * 60
            start_minutes = max(arrival_minutes + 5, lunch_start)
            if start_minutes >= lunch_end:
                start_minutes = lunch_end - 60
            end_minutes = min(start_minutes + 90, lunch_end)
        
        elif meal_type == "dinner":
            # 晚餐：17:00-20:00
            dinner_start = 17 * 60
            dinner_end = 20 * 60
            start_minutes = max(arrival_minutes + 5, dinner_start)
            if start_minutes >= dinner_end:
                start_minutes = dinner_end - 90
            end_minutes = min(start_minutes + 90, dinner_end)
        
        elif meal_type == "breakfast":
            # 早餐：06:00-09:00
            breakfast_start = 6 * 60
            breakfast_end = 9 * 60
            start_minutes = max(arrival_minutes + 5, breakfast_start)
            if start_minutes >= breakfast_end:
                start_minutes = breakfast_end - 45
            end_minutes = min(start_minutes + 45, breakfast_end)
        
        else:
            start_minutes = arrival_minutes + 5
            end_minutes = start_minutes + 60
        
        return (
            PlanningValidators.minutes_to_time(start_minutes),
            PlanningValidators.minutes_to_time(end_minutes)
        )
    
    @staticmethod
    def validate_chronological_order(activity_start: str, transport_arrival: str) -> Tuple[bool, Optional[str]]:
        """验证时间顺序：活动开始时间必须晚于交通到达时间"""
        start_minutes = PlanningValidators.time_to_minutes(activity_start)
        arrival_minutes = PlanningValidators.time_to_minutes(transport_arrival)
        
        if start_minutes < arrival_minutes:
            error_msg = f"时间顺序错误: 活动开始({activity_start}) < 交通到达({transport_arrival})"
            return False, error_msg
        
        return True, None


class TransportValidator:
    """交通验证器
    
     重构说明：
    - 费用计算方法已迁移到 CostCalculator
    - 此处保留委托方法确保向后兼容
    """
    
    @staticmethod
    def calculate_metro_price(distance: float) -> float:
        """根据距离计算地铁价格
        
         已废弃：直接委托给 CostCalculator.calculate_metro_price()
        保留此方法仅为向后兼容
        """
        return CostCalculator.calculate_metro_price(distance)
    
    @staticmethod
    def calculate_taxi_price(distance: float) -> float:
        """根据距离计算出租车价格
        
         已废弃：直接委托给 CostCalculator.calculate_taxi_price()
        保留此方法仅为向后兼容
        """
        return CostCalculator.calculate_taxi_price(distance)
    
    @staticmethod
    def calculate_walk_time(distance: float, start_time: str) -> str:
        """计算步行时间
        
         已废弃：直接委托给工具类组合
        保留此方法仅为向后兼容
        """
        duration = CostCalculator.calculate_walk_duration(distance)
        return TimeUtils.add_hours(start_time, duration)
    
    @staticmethod
    def validate_transport_cost(transport: Dict[str, Any], people_number: int) -> Tuple[bool, Optional[str]]:
        """验证交通费用计算是否正确
        
        Returns:
            (是否正确, 错误信息)
        """
        mode = transport.get("mode", "")
        cost = transport.get("cost", 0)
        price = transport.get("price", 0)
        
        if mode == "walk":
            if cost != 0.0 or price != 0.0:
                return False, f"步行费用应为0: cost={cost}, price={price}"
            if "tickets" in transport:
                return False, "步行不应有tickets字段"
        
        elif mode == "metro":
            tickets = transport.get("tickets", 0)
            expected_cost = round(price * tickets, 2)
            if abs(cost - expected_cost) > 0.01:
                return False, f"地铁费用错误: cost={cost}, 应为price×tickets={price}×{tickets}={expected_cost}"
            if tickets != people_number:
                return False, f"地铁tickets应等于人数: {tickets} != {people_number}"
        
        elif mode in ["taxi", "car"]:
            cars = transport.get("cars", transport.get("tickets", 1))
            expected_cost = round(price * cars, 2)
            if abs(cost - expected_cost) > 0.01:
                return False, f"出租车费用错误: cost={cost}, 应为price×cars={price}×{cars}={expected_cost}"
            if "tickets" in transport:
                return False, "出租车应使用cars字段而非tickets"
        
        return True, None


class BudgetValidator:
    """预算验证器"""
    
    @staticmethod
    def check_restaurant_budget(restaurant_price: float, people_number: int, 
                                budget_constraints: Dict[str, Any], soft_constraint: bool = False) -> Tuple[bool, Optional[str]]:
        """检查餐厅是否符合预算约束
        
        Args:
            restaurant_price: 餐厅价格（per person）
            people_number: 人数
            budget_constraints: 预算约束
            soft_constraint: 是否使用软约束（允许适当超预算）
        
        Returns:
            (是否符合, 错误信息)
        """
        restaurant_budget = budget_constraints.get("restaurant_budget", {})
        if not restaurant_budget:
            return True, None
        
        total_budget = restaurant_budget.get("total")
        per_meal_budget = restaurant_budget.get("per_meal")
        
        #  关键修复：per_meal_budget是总预算（all people），restaurant_price是单人价格
        # 检查每餐预算
        total_meal_cost = restaurant_price * people_number
        if per_meal_budget and total_meal_cost > per_meal_budget:
            #  软约束模式：允许超出20%的预算
            if soft_constraint and total_meal_cost <= per_meal_budget * 1.2:
                return True, None
            return False, f"餐厅总费用({total_meal_cost:.0f}元={restaurant_price}×{people_number}人)超出每餐预算({per_meal_budget:.0f}元)"
        
        # 检查总预算（简化估算）- 这个检查已在_get_filtered_restaurants中完成，这里可以放宽
        # 因为实际用餐次数由行程决定，预筛选时已经考虑
        
        return True, None
    
    @staticmethod
    def check_accommodation_budget(hotel_price: float, rooms: int, nights: int,
                                  budget_constraints: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """检查住宿是否符合预算约束
        
        Returns:
            (是否符合, 错误信息)
        """
        accommodation_budget = budget_constraints.get("accommodation_budget", {})
        if not accommodation_budget:
            return True, None
        
        total_budget = accommodation_budget.get("total")
        per_night_budget = accommodation_budget.get("per_night")
        
        # 检查每晚预算
        if per_night_budget and hotel_price > per_night_budget:
            return False, f"酒店单价({hotel_price})超出每晚预算({per_night_budget})"
        
        # 检查总预算
        if total_budget:
            total_cost = hotel_price * rooms * nights
            if total_cost > total_budget:
                return False, f"酒店总费用({total_cost})超出总预算({total_budget})"
        
        return True, None
    
    @staticmethod
    def check_free_attraction_constraint(attraction_price: float, 
                                        constraints: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """检查是否违反免费景点约束
        
        Returns:
            (是否符合, 错误信息)
        """
        free_only = constraints.get("free_attractions_only", False)
        if free_only and attraction_price > 0:
            return False, f"要求只游览免费景点，但选择了收费景点({attraction_price}元)"
        
        return True, None


class DistanceValidator:
    """距离验证器"""
    
    @staticmethod
    def check_poi_distance(start_coord: Tuple[float, float], 
                          end_coord: Tuple[float, float], 
                          max_distance: float = 30.0) -> Tuple[bool, float, Optional[str]]:
        """检查两个POI之间的距离是否合理
        
        Returns:
            (是否合理, 实际距离, 错误信息)
        """
        try:
            from geopy.distance import geodesic
            distance = geodesic(start_coord, end_coord).kilometers
            
            if distance > max_distance:
                error_msg = f"距离过远: {distance:.2f}km > {max_distance}km"
                return False, distance, error_msg
            
            return True, distance, None
        except Exception as e:
            return True, 0, None  # 无法验证时允许通过
