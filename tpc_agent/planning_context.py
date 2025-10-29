"""规划上下文 - 封装规划过程中需要的所有状态和配置"""
from dataclasses import dataclass, field
from typing import Dict, Any, Set, Optional


@dataclass
class UsedPOIs:
    """已使用的POI跟踪"""
    attractions: Set[str] = field(default_factory=set)
    restaurants: Set[str] = field(default_factory=set)
    accommodations: Set[str] = field(default_factory=set)
    
    def add_attraction(self, name: str):
        self.attractions.add(name)
    
    def add_restaurant(self, name: str):
        self.restaurants.add(name)
    
    def add_accommodation(self, name: str):
        self.accommodations.add(name)


@dataclass
class AccumulatedCosts:
    """累计费用跟踪"""
    accommodation: float = 0.0
    restaurant: float = 0.0
    transport: float = 0.0
    attraction: float = 0.0
    
    @property
    def total(self) -> float:
        return self.accommodation + self.restaurant + self.transport + self.attraction


@dataclass
class PlanningContext:
    """规划上下文 - 统一管理规划过程中的所有参数"""
    # 基础信息
    target_city: str
    people_number: int
    days: int
    
    # 约束条件
    constraints: Dict[str, Any]
    
    # 交通边界
    transport_boundaries: Dict[str, Any]
    
    # 已使用的POI
    used_pois: UsedPOIs = field(default_factory=UsedPOIs)
    
    # 累计费用
    accumulated_costs: AccumulatedCosts = field(default_factory=AccumulatedCosts)
    
    # 当前位置（跨天跟踪）
    current_location: Optional[str] = None
    
    # POI选择器和交通生成器
    poi_selector: Any = None
    transport_generator: Any = None
    
    def get_max_distance(self) -> float:
        """获取最大移动距离限制"""
        return self.constraints.get("max_distance_per_day", 30.0)
    
    def has_accommodation_budget(self) -> bool:
        """检查是否有住宿预算约束"""
        budget = self.constraints.get("accommodation_budget", {})
        return budget.get("total") is not None or budget.get("per_night") is not None
    
    def get_remaining_accommodation_budget(self) -> Optional[float]:
        """获取剩余住宿预算"""
        budget = self.constraints.get("accommodation_budget", {})
        total = budget.get("total")
        if total is not None:
            return total - self.accumulated_costs.accommodation
        return None

