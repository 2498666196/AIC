"""费用计算工具类 - 统一的交通和住宿费用计算"""
from typing import Dict, Any


class CostCalculator:
    """费用计算工具类 - 提供各类费用计算功能"""
    
    # ==================== 地铁费用计算 ====================
    
    @staticmethod
    def calculate_metro_price(distance: float) -> float:
        """根据距离计算地铁单人价格
        
        基于Transportation API的定价逻辑：
        - ≤4km: 2元
        - 4-9km: 3元
        - 9-14km: 4元
        - 14-21km: 5元
        - 21-28km: 6元
        - 每增加15km: +1元
        
        Args:
            distance: 距离（公里）
        
        Returns:
            单人地铁价格（元）
        
        Examples:
            >>> CostCalculator.calculate_metro_price(3.5)
            2
            >>> CostCalculator.calculate_metro_price(10)
            4
        """
        if distance <= 4:
            return 2
        elif distance <= 9:
            return 3
        elif distance <= 14:
            return 4
        elif distance <= 21:
            return 5
        elif distance <= 28:
            return 6
        elif distance <= 37:
            return 7
        elif distance <= 48:
            return 8
        elif distance <= 61:
            return 9
        else:
            extra_distance = distance - 61
            extra_cost = (extra_distance + 14) // 15
            return 9 + extra_cost
    
    @staticmethod
    def calculate_metro_cost(distance: float, people_number: int) -> Dict[str, Any]:
        """计算地铁总费用（多人）
        
        Args:
            distance: 距离（公里）
            people_number: 人数
        
        Returns:
            包含price（单价）、tickets、cost（总价）的字典
        
        Examples:
            >>> CostCalculator.calculate_metro_cost(10, 2)
            {'price': 4, 'tickets': 2, 'cost': 8, 'distance': 10}
        """
        price = CostCalculator.calculate_metro_price(distance)
        return {
            'price': price,
            'tickets': people_number,
            'cost': price * people_number,
            'distance': round(distance, 2)
        }
    
    # ==================== 出租车费用计算 ====================
    
    @staticmethod
    def calculate_taxi_price(distance: float) -> float:
        """根据距离计算出租车价格（单辆车）
        
        基于Transportation API的定价逻辑：
        - ≤1.8km: 11元（起步价）
        - 1.8-10km: 起步价 + (距离-1.8) × 3.5元/km
        - >10km: 起步价 + 8.2km×3.5 + (距离-10)×4.5元/km
        
        Args:
            distance: 距离（公里）
        
        Returns:
            单辆车的出租车价格（元）
        
        Examples:
            >>> CostCalculator.calculate_taxi_price(5)
            22.2  # 11 + (5-1.8)*3.5
        """
        if distance <= 1.8:
            return 11.0
        elif distance <= 10:
            return 11.0 + (distance - 1.8) * 3.5
        else:
            return 11.0 + (10 - 1.8) * 3.5 + (distance - 10) * 4.5
    
    @staticmethod
    def calculate_taxi_cost(distance: float, people_number: int) -> Dict[str, Any]:
        """计算出租车总费用（多人）
        
        注意：出租车按车计费，1-4人共用一辆车
        
        Args:
            distance: 距离（公里）
            people_number: 人数
        
        Returns:
            包含price（单车价）、cars、cost（总价）的字典
        
        Examples:
            >>> CostCalculator.calculate_taxi_cost(5, 3)
            {'price': 22.2, 'cars': 1, 'cost': 22.2, 'distance': 5}
        """
        price = CostCalculator.calculate_taxi_price(distance)
        # 每辆车最多坐4人
        cars = max(1, (people_number + 3) // 4)
        
        return {
            'price': round(price, 2),
            'cars': cars,
            'cost': round(price * cars, 2),
            'distance': round(distance, 2)
        }
    
    # ==================== 步行费用计算 ====================
    
    @staticmethod
    def calculate_walk_cost(distance: float) -> Dict[str, Any]:
        """计算步行费用（免费）
        
        Args:
            distance: 距离（公里）
        
        Returns:
            包含price、cost的字典
        
        Examples:
            >>> CostCalculator.calculate_walk_cost(1.5)
            {'price': 0.0, 'cost': 0.0, 'distance': 1.5}
        """
        return {
            'price': 0.0,
            'cost': 0.0,
            'distance': round(distance, 2)
        }
    
    # ==================== 住宿费用计算 ====================
    
    @staticmethod
    def calculate_accommodation_rooms(people_number: int, numbed: int) -> int:
        """计算所需房间数
        
        Args:
            people_number: 人数
            numbed: 每间房的床位数
        
        Returns:
            所需房间数
        
        Examples:
            >>> CostCalculator.calculate_accommodation_rooms(3, 1)
            3  # 单人房，3人需要3间
            >>> CostCalculator.calculate_accommodation_rooms(3, 2)
            2  # 双人房，3人需要2间
        """
        if numbed == 1:
            # 单人房：每人一间
            return people_number
        else:
            # 多人房：向上取整
            return max(1, (people_number + numbed - 1) // numbed)
    
    @staticmethod
    def calculate_accommodation_cost(price: float, people_number: int, 
                                    numbed: int, nights: int = 1) -> Dict[str, Any]:
        """计算住宿费用
        
        注意：住宿按房间计费，cost = price × rooms × nights
        
        Args:
            price: 每间房每晚价格
            people_number: 人数
            numbed: 每间房的床位数
            nights: 住宿晚数
        
        Returns:
            包含price、rooms、nights、cost的字典
        
        Examples:
            >>> CostCalculator.calculate_accommodation_cost(300, 2, 2, 1)
            {'price': 300, 'rooms': 1, 'nights': 1, 'cost': 300, 'room_type': 2}
        """
        rooms = CostCalculator.calculate_accommodation_rooms(people_number, numbed)
        
        return {
            'price': price,
            'rooms': rooms,
            'nights': nights,
            'cost': price * rooms * nights,
            'room_type': numbed
        }
    
    # ==================== 景点/餐厅费用计算 ====================
    
    @staticmethod
    def calculate_per_person_cost(price: float, people_number: int) -> Dict[str, Any]:
        """计算按人头计费的费用（景点门票、餐厅）
        
        Args:
            price: 单人价格
            people_number: 人数
        
        Returns:
            包含price、tickets、cost的字典
        
        Examples:
            >>> CostCalculator.calculate_per_person_cost(50, 2)
            {'price': 50, 'tickets': 2, 'cost': 100}
        """
        return {
            'price': float(price),
            'tickets': people_number,
            'cost': float(price) * people_number
        }
    
    # ==================== 交通时间计算 ====================
    
    @staticmethod
    def calculate_walk_duration(distance: float) -> float:
        """计算步行时长（小时）
        
        Args:
            distance: 距离（公里）
        
        Returns:
            时长（小时）
        
        Examples:
            >>> CostCalculator.calculate_walk_duration(2.5)
            0.5  # 2.5km ÷ 5km/h = 0.5小时
        """
        walking_speed = 5.0  # km/h
        return distance / walking_speed
    
    @staticmethod
    def calculate_metro_duration(distance: float) -> float:
        """计算地铁时长（小时）
        
        Args:
            distance: 距离（公里）
        
        Returns:
            时长（小时）
        
        Examples:
            >>> CostCalculator.calculate_metro_duration(15)
            0.5  # 15km ÷ 30km/h = 0.5小时
        """
        metro_speed = 30.0  # km/h
        return distance / metro_speed
    
    @staticmethod
    def calculate_taxi_duration(distance: float) -> float:
        """计算出租车时长（小时）
        
        Args:
            distance: 距离（公里）
        
        Returns:
            时长（小时）
        
        Examples:
            >>> CostCalculator.calculate_taxi_duration(20)
            0.5  # 20km ÷ 40km/h = 0.5小时
        """
        taxi_speed = 40.0  # km/h
        return distance / taxi_speed
    
    # ==================== 预算分配 ====================
    
    @staticmethod
    def allocate_budget(total_budget: float, days: int, people_number: int) -> Dict[str, float]:
        """自动分配总预算到各项费用
        
        标准分配比例：
        - 城际交通: 25%
        - 住宿: 40%
        - 餐饮: 20%
        - 景点: 10%
        - 市内交通: 5%
        
        Args:
            total_budget: 总预算
            days: 旅行天数
            people_number: 人数
        
        Returns:
            各项预算分配字典
        
        Examples:
            >>> CostCalculator.allocate_budget(10000, 3, 2)
            {
                'intercity_transport': 2500,
                'accommodation_total': 4000,
                'accommodation_per_night': 2000,
                'restaurant_total': 2000,
                'restaurant_per_meal': 400,
                'attraction_total': 1000,
                'innercity_transport': 500
            }
        """
        # 标准分配比例
        intercity_ratio = 0.25
        accommodation_ratio = 0.40
        restaurant_ratio = 0.20
        attraction_ratio = 0.10
        innercity_ratio = 0.05
        
        # 计算各项预算
        intercity_budget = total_budget * intercity_ratio
        accommodation_budget = total_budget * accommodation_ratio
        restaurant_budget = total_budget * restaurant_ratio
        attraction_budget = total_budget * attraction_ratio
        innercity_budget = total_budget * innercity_ratio
        
        # 计算每晚/每餐预算
        nights = max(1, days - 1)
        meals = max(1, (days - 1) * 2 + 1)  # 估算餐数
        
        return {
            'intercity_transport': round(intercity_budget, 2),
            'accommodation_total': round(accommodation_budget, 2),
            'accommodation_per_night': round(accommodation_budget / nights, 2),
            'restaurant_total': round(restaurant_budget, 2),
            'restaurant_per_meal': round(restaurant_budget / meals, 2),
            'attraction_total': round(attraction_budget, 2),
            'innercity_transport': round(innercity_budget, 2)
        }
    
    # ==================== 预算检查 ====================
    
    @staticmethod
    def check_budget_exceeded(accumulated_cost: float, budget: float, 
                             buffer_ratio: float = 0.1) -> bool:
        """检查是否超出预算
        
        Args:
            accumulated_cost: 累计费用
            budget: 预算
            buffer_ratio: 缓冲比例（允许超出10%）
        
        Returns:
            是否超出预算
        
        Examples:
            >>> CostCalculator.check_budget_exceeded(1050, 1000)
            False  # 1050 < 1000 * 1.1
            >>> CostCalculator.check_budget_exceeded(1200, 1000)
            True   # 1200 > 1000 * 1.1
        """
        return accumulated_cost > budget * (1 + buffer_ratio)

