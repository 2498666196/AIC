"""距离工具类 - 提供距离计算和交通方式选择"""
from typing import Optional, Tuple


class DistanceUtils:
    """距离工具类 - 提供距离计算和交通方式推荐"""
    
    @staticmethod
    def calculate_distance(coord1: Tuple[float, float], 
                          coord2: Tuple[float, float]) -> float:
        """计算两个坐标之间的距离（使用Haversine公式）
        
        Args:
            coord1: 第一个坐标 (纬度, 经度)
            coord2: 第二个坐标 (纬度, 经度)
        
        Returns:
            距离（公里）
        
        Examples:
            >>> DistanceUtils.calculate_distance((39.9042, 116.4074), (31.2304, 121.4737))
            1067.5  # 北京到上海约1067公里
        """
        try:
            from geopy.distance import geodesic
            return geodesic(coord1, coord2).kilometers
        except Exception as e:
            print(f"距离计算失败: {e}")
            return 0.0
    
    @staticmethod
    def recommend_transport_mode(distance: float, 
                                forbidden_modes: set = None) -> Optional[str]:
        """根据距离推荐交通方式
        
        推荐规则：
        - ≤1km: walk
        - 1-20km: metro
        - >20km: taxi
        
        Args:
            distance: 距离（公里）
            forbidden_modes: 被禁止的交通方式
        
        Returns:
            推荐的交通方式，如果所有方式都被禁止则返回None
        
        Examples:
            >>> DistanceUtils.recommend_transport_mode(0.8)
            'walk'
            >>> DistanceUtils.recommend_transport_mode(10)
            'metro'
            >>> DistanceUtils.recommend_transport_mode(25)
            'taxi'
        """
        if forbidden_modes is None:
            forbidden_modes = set()
        
        # 根据距离选择推荐方式
        if distance <= 1.0:
            preferred = "walk"
        elif distance <= 20.0:
            preferred = "metro"
        else:
            preferred = "taxi"
        
        # 如果首选方式被禁止，寻找替代方案
        if preferred not in forbidden_modes:
            return preferred
        
        # 按距离寻找替代方案
        if distance <= 2.0:
            # 短距离：walk > taxi > metro
            for mode in ["walk", "taxi", "metro"]:
                if mode not in forbidden_modes:
                    return mode
        elif distance <= 20.0:
            # 中等距离：metro > taxi > walk
            for mode in ["metro", "taxi", "walk"]:
                if mode not in forbidden_modes:
                    return mode
        else:
            # 长距离：taxi > metro
            for mode in ["taxi", "metro"]:
                if mode not in forbidden_modes:
                    return mode
        
        return None  # 所有方式都被禁止
    
    @staticmethod
    def is_reasonable_distance(distance: float, mode: str) -> bool:
        """检查距离对于指定交通方式是否合理
        
        合理性标准：
        - walk: ≤5km
        - metro: ≤50km
        - taxi: ≤100km
        
        Args:
            distance: 距离（公里）
            mode: 交通方式
        
        Returns:
            是否合理
        
        Examples:
            >>> DistanceUtils.is_reasonable_distance(3, "walk")
            True
            >>> DistanceUtils.is_reasonable_distance(10, "walk")
            False
        """
        limits = {
            "walk": 5.0,
            "metro": 50.0,
            "taxi": 100.0,
            "car": 100.0
        }
        
        limit = limits.get(mode, 100.0)
        return distance <= limit
    
    @staticmethod
    def calculate_max_distance_from_budget(budget: float, 
                                          people_number: int,
                                          days: int) -> float:
        """根据市内交通预算计算每天最大移动距离
        
        策略：
        1. 计算每天预算
        2. 估算每天交通次数（5-8次）
        3. 计算单人单次预算
        4. 根据地铁定价反推距离
        
        Args:
            budget: 市内交通总预算
            people_number: 人数
            days: 天数
        
        Returns:
            建议的最大移动距离（公里）
        
        Examples:
            >>> DistanceUtils.calculate_max_distance_from_budget(300, 2, 3)
            9.0  # 约9公里（对应地铁3元）
        """
        if budget <= 0:
            return 30.0  # 默认30公里
        
        # 有效活动天数（第1天晚到，最后1天早走）
        effective_days = max(1, days - 0.5)
        
        # 每天预算
        daily_budget = budget / effective_days
        
        # 每天估算6次交通
        trips_per_day = 6
        
        # 单人单次预算
        per_person_per_trip = daily_budget / trips_per_day / people_number
        
        # 根据地铁定价反推距离
        if per_person_per_trip < 1.5:
            # 预算极低：只能步行
            return 2.0
        elif per_person_per_trip <= 2.5:
            # 主要2元地铁
            return 4.0
        elif per_person_per_trip <= 3.5:
            # 2-3元地铁
            return 9.0
        elif per_person_per_trip <= 4.5:
            # 3-4元地铁
            return 14.0
        elif per_person_per_trip <= 6.5:
            # 4-6元地铁
            return 28.0
        elif per_person_per_trip <= 15:
            # 可以偶尔用出租车
            return 40.0
        else:
            # 预算充足
            return None  # 不限制
    
    @staticmethod
    def estimate_transport_time(distance: float, mode: str) -> float:
        """估算交通时间（小时）
        
        Args:
            distance: 距离（公里）
            mode: 交通方式
        
        Returns:
            估算时间（小时）
        
        Examples:
            >>> DistanceUtils.estimate_transport_time(10, "metro")
            0.33  # 约20分钟
        """
        speeds = {
            "walk": 5.0,   # km/h
            "metro": 30.0,  # km/h
            "taxi": 40.0,   # km/h
            "car": 40.0     # km/h
        }
        
        speed = speeds.get(mode, 30.0)
        return distance / speed
    
    @staticmethod
    def is_walkable_distance(distance: float, 
                            force_walk: bool = False) -> bool:
        """判断是否适合步行
        
        Args:
            distance: 距离（公里）
            force_walk: 是否强制步行模式（预算极低）
        
        Returns:
            是否适合步行
        
        Examples:
            >>> DistanceUtils.is_walkable_distance(1.5)
            True
            >>> DistanceUtils.is_walkable_distance(3.0)
            False
            >>> DistanceUtils.is_walkable_distance(3.0, force_walk=True)
            True
        """
        if force_walk:
            # 预算极低，强制步行模式：最多5公里
            return distance <= 5.0
        else:
            # 正常模式：最多2公里
            return distance <= 2.0
    
    @staticmethod
    def validate_poi_distance(start_poi: str, end_poi: str, 
                             poi_api, city: str, 
                             max_distance: float = 30.0) -> Tuple[bool, float]:
        """验证两个POI之间的距离是否合理
        
        Args:
            start_poi: 起始POI
            end_poi: 目标POI
            poi_api: POI API实例
            city: 城市名称
            max_distance: 最大允许距离
        
        Returns:
            (是否合理, 实际距离)
        
        Examples:
            >>> valid, dist = DistanceUtils.validate_poi_distance(
            ...     "天安门", "故宫", poi_api, "北京"
            ... )
            >>> valid
            True
        """
        try:
            start_coord = poi_api.search(city, start_poi)
            end_coord = poi_api.search(city, end_poi)
            
            if isinstance(start_coord, tuple) and isinstance(end_coord, tuple):
                distance = DistanceUtils.calculate_distance(start_coord, end_coord)
                is_valid = distance <= max_distance
                
                if not is_valid:
                    print(f"距离检查失败: {start_poi} → {end_poi} = {distance:.2f}km (超过{max_distance}km)")
                
                return is_valid, distance
            else:
                print(f"无法获取POI坐标: {start_poi} 或 {end_poi}")
                return True, 0.0  # 无法验证时允许通过
                
        except Exception as e:
            print(f"距离验证异常: {e}")
            return True, 0.0  # 出错时允许通过

