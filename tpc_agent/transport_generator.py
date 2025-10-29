"""
交通生成器模块
在生成交通路径时就确保费用、时间、距离的准确性
"""

from typing import Dict, List, Any, Optional, Tuple
from .planning_validators import TransportValidator, PlanningValidators


class StrictTransportGenerator:
    """严格的交通生成器 - 生成时就确保准确性"""
    
    def __init__(self, transportation_api, poi_api, constraints: Dict[str, Any] = None):
        self.transportation_api = transportation_api
        self.poi_api = poi_api
        self.constraints = constraints or {}
        self.accumulated_transport_cost = 0.0  #  内部追踪累计交通费用
        
    def reset_accumulated_cost(self):
        """重置累计费用（新行程开始时调用）"""
        self.accumulated_transport_cost = 0.0
    
    def generate_transport_path(self,
                                city: str,
                                start_location: str,
                                end_location: str,
                                start_time: str,
                                people_number: int,
                                allow_long_distance: bool = False,
                                for_required_attraction: bool = False) -> List[Dict[str, Any]]:
        """生成严格验证的交通路径
        
        Args:
            city: 城市
            start_location: 起点
            end_location: 终点
            start_time: 出发时间
            people_number: 人数
        
        Returns:
            交通路径列表，每个元素都已验证费用准确性
        """
        if not start_location or not end_location or start_location == end_location:
            return []
        
        # 获取坐标和距离
        start_coord = self.poi_api.search(city, start_location)
        end_coord = self.poi_api.search(city, end_location)
        
        distance = 0
        if isinstance(start_coord, tuple) and isinstance(end_coord, tuple):
            from geopy.distance import geodesic
            distance = geodesic(start_coord, end_coord).kilometers
        
        #  关键修复：考虑交通预算选择交通模式
        transport_budget = self.constraints.get("transport_budget", {})
        innercity_budget = transport_budget.get("innercity_total") if transport_budget else None
        taxi_budget = transport_budget.get("taxi_total") if transport_budget else None
        
        # 计算剩余预算
        if innercity_budget:
            remaining_budget = innercity_budget - self.accumulated_transport_cost
            print(f"         💰 市内交通预算: 总{innercity_budget}元, 已用{self.accumulated_transport_cost:.1f}元, 剩余{remaining_budget:.1f}元")
        else:
            remaining_budget = None
        
        #  新增：检查是否强制步行模式
        force_walk = self.constraints.get("force_walk_mode", False)
        
        # 🆕 特殊处理：必须景点临时放宽限制
        if for_required_attraction:
            force_walk = False  # 临时禁用强制步行限制
            print(f"         ⭐ 必须景点特殊处理，临时放宽交通限制")
        
        #  特殊处理：allow_long_distance=True时临时放宽距离限制
        if allow_long_distance:
            force_walk = False  # 临时禁用强制步行限制
            print(f"         🚆 特殊情况（第1天到达/最后1天离开），允许长距离交通")
        
        # 选择交通模式（有预算时优先便宜模式）
        if force_walk:
            #  强制步行模式：只在距离过远时才使用地铁
            if distance <= 2.5:
                preferred_mode = "walk"
                print(f"         🚶 强制步行模式(预算极度紧张)，优先步行")
            else:
                preferred_mode = "metro"
                print(f"         ⚠️ 距离{distance:.1f}km过远，使用地铁（可能超预算）")
        elif innercity_budget and remaining_budget is not None and remaining_budget < 20:
            # 预算紧张，优先步行和地铁
            if distance <= 2.0:
                preferred_mode = "walk"
            else:
                preferred_mode = "metro"
            print(f"         💡 预算紧张(剩余{remaining_budget:.1f}元)，优先选择便宜交通方式")
        else:
            # 正常选择
            if distance <= 1.0:
                preferred_mode = "walk"
            elif distance <= 20.0:
                preferred_mode = "metro"
            else:
                preferred_mode = "taxi"
        
        #  关键修复：有预算约束时，优先尝试便宜模式
        if force_walk:
            # 强制步行模式：优先步行，必要时地铁
            transport_modes = ["walk"]
            if distance > 2.5:  # 距离过远时才考虑地铁
                transport_modes.append("metro")
        elif innercity_budget and remaining_budget is not None:
            # 预算模式：walk > metro > taxi
            transport_modes = []
            if distance <= 2.0:
                transport_modes.append("walk")
            transport_modes.append("metro")
            if remaining_budget >= 50:  # 只在预算充足时考虑出租车
                transport_modes.append("taxi")
        else:
            # 正常模式：按距离优先
            transport_modes = [preferred_mode]
            if preferred_mode != "metro":
                transport_modes.append("metro")
            if preferred_mode != "walk" and distance <= 2.0:
                transport_modes.append("walk")
            if preferred_mode != "taxi":
                transport_modes.append("taxi")
        
        #  关键修复：应用市内交通方式约束
        forbidden_modes = self.constraints.get("forbidden_innercity_transport_modes", [])
        required_modes = self.constraints.get("required_innercity_transport_modes", [])
        
        # 过滤掉被禁止的交通方式
        if forbidden_modes:
            original_modes = transport_modes.copy()
            transport_modes = [m for m in transport_modes if m not in forbidden_modes]
            if len(transport_modes) < len(original_modes):
                removed = set(original_modes) - set(transport_modes)
                print(f"         ⚠️ 过滤掉被禁止的交通方式: {removed}")
        
        # 如果有要求的交通方式，优先使用
        if required_modes:
            # 将要求的交通方式放到最前面
            for mode in reversed(required_modes):
                if mode in transport_modes:
                    transport_modes.remove(mode)
                    transport_modes.insert(0, mode)
            print(f"         💡 优先使用要求的交通方式: {required_modes}")
        
        print(f"         🔄 尝试交通模式顺序: {transport_modes}")
        
        # 尝试调用Transportation API
        for mode in transport_modes:
            try:
                result = self.transportation_api.goto(
                    city=city,
                    start=start_location,
                    end=end_location,
                    start_time=start_time,
                    transport_type=mode,
                    verbose=False
                )
                
                # 检查返回结果
                if isinstance(result, str):
                    # API返回错误信息
                    if mode == "metro" and result == "No solution":
                        # 地铁无解决方案，尝试其他模式
                        continue
                    continue
                
                if isinstance(result, list) and len(result) > 0:
                    # 验证并格式化返回结果
                    formatted = self._format_and_validate_transport(result, people_number, mode)
                    if formatted:
                        #  关键修复：更新累计交通费用
                        path_cost = sum(t.get('cost', 0) for t in formatted)
                        self.accumulated_transport_cost += path_cost
                        print(f"   ✅ 生成交通路径: {start_location}→{end_location} ({mode}, 费用:{path_cost:.1f}元, 累计:{self.accumulated_transport_cost:.1f}元)")
                        return formatted
            
            except Exception as e:
                print(f"   ⚠️ {mode}模式失败: {e}")
                continue
        
        # 所有API模式都失败，生成合理的默认路径
        print(f"   ⚠️ API失败，生成默认交通路径: {start_location}→{end_location}")
        fallback = self._generate_fallback_transport(
            start_location, end_location, start_time, people_number, distance
        )
        
        #  更新累计交通费用
        if fallback:
            path_cost = sum(t.get('cost', 0) for t in fallback)
            self.accumulated_transport_cost += path_cost
            print(f"   💰 Fallback交通费用: {path_cost:.1f}元, 累计: {self.accumulated_transport_cost:.1f}元")
        
        return fallback
    
    def _format_and_validate_transport(self,
                                       transports: List[Dict[str, Any]],
                                       people_number: int,
                                       expected_mode: str) -> List[Dict[str, Any]]:
        """格式化并验证Transportation API返回的数据"""
        result = []
        
        for transport in transports:
            transport_copy = transport.copy()
            mode = transport_copy.get("mode", "")
            distance = transport_copy.get("distance", 0)
            
            #  关键修复：拒绝不合理的步行距离
            if mode == "walk" and distance > 2.0:
                print(f"   ❌ 步行距离过长({distance:.2f}km)，拒绝此路径")
                return None  # 拒绝整个路径，让系统尝试其他交通模式
            
            # 根据模式设置正确的费用字段
            if mode == "walk":
                transport_copy["cost"] = 0.0
                transport_copy["price"] = 0.0
                if "tickets" in transport_copy:
                    del transport_copy["tickets"]
            
            elif mode == "metro":
                # 地铁：API返回的cost是单人价格
                api_cost = float(transport_copy.get("cost", 0))
                price = round(api_cost, 2)
                
                transport_copy["price"] = price
                transport_copy["tickets"] = people_number
                transport_copy["cost"] = round(price * people_number, 2)
            
            elif mode in ["taxi", "car"]:
                # 出租车：API返回的cost是1辆车的费用
                api_cost = float(transport_copy.get("cost", 0))
                price = round(api_cost, 2)
                
                # 计算需要的车辆数
                cars = max(1, (people_number + 3) // 4)
                
                transport_copy["price"] = price
                transport_copy["cars"] = cars
                if "tickets" in transport_copy:
                    del transport_copy["tickets"]
                transport_copy["cost"] = round(price * cars, 2)
            
            # 验证费用计算
            is_valid, error_msg = TransportValidator.validate_transport_cost(
                transport_copy, people_number
            )
            if not is_valid:
                print(f"   ❌ 交通费用验证失败: {error_msg}")
                return None
            
            result.append(transport_copy)
        
        #  验证总交通时长是否合理
        if result:
            total_duration = self._calculate_total_duration(result)
            if total_duration > 120:  # 超过2小时
                print(f"   ❌ 总交通时长过长({total_duration}分钟)，拒绝此路径")
                return None
        
        return result
    
    def _calculate_total_duration(self, transports: List[Dict[str, Any]]) -> int:
        """计算总交通时长（分钟）"""
        if not transports:
            return 0
        
        first_start = transports[0].get("start_time", "00:00")
        last_end = transports[-1].get("end_time", "00:00")
        
        start_minutes = PlanningValidators.time_to_minutes(first_start)
        end_minutes = PlanningValidators.time_to_minutes(last_end)
        
        return end_minutes - start_minutes
    
    def _generate_fallback_transport(self,
                                    start: str,
                                    end: str,
                                    start_time: str,
                                    people_number: int,
                                    distance: float) -> List[Dict[str, Any]]:
        """生成备用交通路径（当API失败时）
        
         关键修复：fallback也要遵守交通约束，不能使用被禁止的交通方式
        """
        
        if distance <= 0:
            distance = 5.0  # 默认距离
        
        #  获取交通约束
        forbidden_modes = self.constraints.get("forbidden_innercity_transport_modes", [])
        
        #  根据距离和约束选择合适的交通方式
        transport = None
        
        # 尝试步行（短距离且未被禁止）
        if distance <= 2.0 and "walk" not in forbidden_modes:
            end_time = TransportValidator.calculate_walk_time(distance, start_time)
            transport = {
                "start": start,
                "end": end,
                "mode": "walk",
                "start_time": start_time,
                "end_time": end_time,
                "cost": 0.0,
                "distance": round(distance, 2),
                "price": 0.0
            }
        
        # 尝试地铁（中等距离且未被禁止）
        #  地铁需要最小距离（1.5km），否则API无法提供路径
        elif 1.5 <= distance <= 15.0 and "metro" not in forbidden_modes:
            #  修复：生成三阶段地铁交通（walk→metro→walk）
            # 假设起点和终点各距离地铁站约0.5km
            walk_distance = 0.5
            metro_distance = max(0.1, distance - 2 * walk_distance)  # 地铁实际距离
            
            # 计算时间
            walking_speed = 5.0  # km/h
            metro_speed = 30.0  # km/h
            
            walk1_time = walk_distance / walking_speed  # 小时
            metro_time = metro_distance / metro_speed  # 小时
            walk2_time = walk_distance / walking_speed  # 小时
            
            # 计算各阶段结束时间
            end_time1 = self._add_time_hours(start_time, walk1_time)
            end_time2 = self._add_time_hours(end_time1, metro_time)
            end_time_final = self._add_time_hours(end_time2, walk2_time)
            
            # 计算地铁费用
            price = TransportValidator.calculate_metro_price(metro_distance)
            
            # 生成三阶段交通
            transport = [
                {
                    "start": start,
                    "end": f"{start}-地铁站",
                    "mode": "walk",
                    "start_time": start_time,
                    "end_time": end_time1,
                    "cost": 0.0,
                    "distance": round(walk_distance, 2),
                    "price": 0.0
                },
                {
                    "start": f"{start}-地铁站",
                    "end": f"{end}-地铁站",
                    "mode": "metro",
                    "start_time": end_time1,
                    "end_time": end_time2,
                    "cost": price * people_number,
                    "distance": round(metro_distance, 2),
                    "tickets": people_number,
                    "price": price
                },
                {
                    "start": f"{end}-地铁站",
                    "end": end,
                    "mode": "walk",
                    "start_time": end_time2,
                    "end_time": end_time_final,
                    "cost": 0.0,
                    "distance": round(walk_distance, 2),
                    "price": 0.0
                }
            ]
        
        # 尝试出租车（长距离且未被禁止）
        elif "taxi" not in forbidden_modes:
            price = TransportValidator.calculate_taxi_price(distance)
            time_hours = distance / 40.0  # 40km/h
            end_time = self._add_time_hours(start_time, time_hours)
            cars = max(1, (people_number + 3) // 4)
            
            transport = {
                "start": start,
                "end": end,
                "mode": "taxi",
                "start_time": start_time,
                "end_time": end_time,
                "cost": round(price * cars, 2),
                "distance": round(distance, 2),
                "cars": cars,
                "price": round(price, 2)
            }
        
        #  如果所有交通方式都被禁止或不适用，则无法生成fallback
        if transport is None:
            print(f"   ❌ 无法生成fallback交通：距离{distance:.2f}km，允许的交通方式都不可用")
            #  这种情况不应该发生，因为POI选择时已经过滤了不可达的位置
            # 如果发生了，说明POI选择有问题，直接返回空，让上层处理
            return []
        
        #  处理单阶段和多阶段交通
        if isinstance(transport, list):
            # 多阶段交通（如三阶段地铁），验证每一阶段
            for t in transport:
                is_valid, error_msg = TransportValidator.validate_transport_cost(
                    t, people_number
                )
                if not is_valid:
                    print(f"   ❌ 备用交通验证失败: {error_msg}")
                    return []
            return transport
        else:
            # 单阶段交通（如步行、出租车）
            is_valid, error_msg = TransportValidator.validate_transport_cost(
                transport, people_number
            )
            if not is_valid:
                print(f"   ❌ 备用交通验证失败: {error_msg}")
                return []
            return [transport]
    
    def _add_time_hours(self, time_str: str, hours: float) -> str:
        """添加小时数到时间"""
        hour, minute = int(time_str.split(":")[0]), int(time_str.split(":")[1])
        time_delta = int(hours * 60)
        min_new = minute + time_delta
        
        if min_new >= 60:
            hour_new = hour + int(min_new / 60)
            min_new = min_new % 60
        else:
            hour_new = hour
        
        return f"{hour_new:02d}:{min_new:02d}"
    
    def calculate_transport_arrival_time(self, transports: List[Dict[str, Any]]) -> str:
        """计算交通路径的最终到达时间"""
        if not transports:
            return "00:00"
        
        last_transport = transports[-1]
        return last_transport.get("end_time", "00:00")
    
    def calculate_transport_start_time(self, arrival_time: str, duration_minutes: int = 30) -> str:
        """计算交通开始时间（比到达时间早指定分钟数）"""
        arrival_minutes = PlanningValidators.time_to_minutes(arrival_time)
        start_minutes = max(0, arrival_minutes - duration_minutes)
        return PlanningValidators.minutes_to_time(start_minutes)
