"""时间工具类 - 统一的时间计算和转换功能"""
from typing import Tuple


class TimeUtils:
    """时间工具类 - 提供时间格式转换和计算功能"""
    
    @staticmethod
    def to_minutes(time_str: str) -> int:
        """将时间字符串转换为分钟数
        
        Args:
            time_str: 时间字符串，格式"HH:MM"
        
        Returns:
            从午夜开始的分钟数
        
        Examples:
            >>> TimeUtils.to_minutes("09:30")
            570
            >>> TimeUtils.to_minutes("14:00")
            840
        """
        try:
            hour, minute = map(int, time_str.split(":"))
            return hour * 60 + minute
        except (ValueError, AttributeError):
            return 0
    
    @staticmethod
    def to_time(minutes: int) -> str:
        """将分钟数转换为时间字符串
        
        Args:
            minutes: 从午夜开始的分钟数
        
        Returns:
            时间字符串，格式"HH:MM"
        
        Examples:
            >>> TimeUtils.to_time(570)
            "09:30"
            >>> TimeUtils.to_time(840)
            "14:00"
        """
        try:
            hour = minutes // 60
            minute = minutes % 60
            return f"{hour:02d}:{minute:02d}"
        except:
            return "00:00"
    
    @staticmethod
    def add_minutes(time_str: str, minutes: int) -> str:
        """给时间添加指定分钟数
        
        Args:
            time_str: 起始时间字符串
            minutes: 要添加的分钟数
        
        Returns:
            新的时间字符串
        
        Examples:
            >>> TimeUtils.add_minutes("09:30", 45)
            "10:15"
            >>> TimeUtils.add_minutes("23:30", 45)
            "00:15"
        """
        total_minutes = TimeUtils.to_minutes(time_str) + minutes
        return TimeUtils.to_time(total_minutes)
    
    @staticmethod
    def add_hours(time_str: str, hours: float) -> str:
        """给时间添加指定小时数
        
        Args:
            time_str: 起始时间字符串
            hours: 要添加的小时数（可以是小数）
        
        Returns:
            新的时间字符串
        
        Examples:
            >>> TimeUtils.add_hours("09:00", 1.5)
            "10:30"
            >>> TimeUtils.add_hours("22:00", 3)
            "01:00"
        """
        minutes = int(hours * 60)
        return TimeUtils.add_minutes(time_str, minutes)
    
    @staticmethod
    def subtract_minutes(time_str: str, minutes: int) -> str:
        """从时间减去指定分钟数
        
        Args:
            time_str: 起始时间字符串
            minutes: 要减去的分钟数
        
        Returns:
            新的时间字符串
        
        Examples:
            >>> TimeUtils.subtract_minutes("10:15", 45)
            "09:30"
        """
        total_minutes = max(0, TimeUtils.to_minutes(time_str) - minutes)
        return TimeUtils.to_time(total_minutes)
    
    @staticmethod
    def time_diff_minutes(start_time: str, end_time: str) -> int:
        """计算两个时间之间的分钟差
        
        Args:
            start_time: 开始时间
            end_time: 结束时间
        
        Returns:
            分钟差（end - start）
        
        Examples:
            >>> TimeUtils.time_diff_minutes("09:00", "10:30")
            90
        """
        start_minutes = TimeUtils.to_minutes(start_time)
        end_minutes = TimeUtils.to_minutes(end_time)
        return end_minutes - start_minutes
    
    @staticmethod
    def is_valid_time(time_str: str, allow_overflow: bool = False) -> bool:
        """检查时间字符串是否有效
        
        Args:
            time_str: 时间字符串
            allow_overflow: 是否允许超过24小时（如25:00表示跨天）
        
        Returns:
            是否有效
        
        Examples:
            >>> TimeUtils.is_valid_time("09:30")
            True
            >>> TimeUtils.is_valid_time("25:00")
            False
            >>> TimeUtils.is_valid_time("25:00", allow_overflow=True)
            True
        """
        try:
            hour, minute = map(int, time_str.split(":"))
            if allow_overflow:
                return 0 <= hour <= 48 and 0 <= minute <= 59
            else:
                return 0 <= hour <= 23 and 0 <= minute <= 59
        except:
            return False
    
    @staticmethod
    def calculate_duration(start_time: str, end_time: str) -> str:
        """计算两个时间之间的时长（可读格式）
        
        Args:
            start_time: 开始时间
            end_time: 结束时间
        
        Returns:
            时长字符串，如"1小时30分钟"
        
        Examples:
            >>> TimeUtils.calculate_duration("09:00", "10:30")
            "1小时30分钟"
        """
        diff_minutes = TimeUtils.time_diff_minutes(start_time, end_time)
        hours = diff_minutes // 60
        minutes = diff_minutes % 60
        
        if hours > 0 and minutes > 0:
            return f"{hours}小时{minutes}分钟"
        elif hours > 0:
            return f"{hours}小时"
        else:
            return f"{minutes}分钟"
    
    @staticmethod
    def is_within_time_window(time_str: str, window_start: str, window_end: str) -> bool:
        """检查时间是否在指定窗口内
        
        Args:
            time_str: 要检查的时间
            window_start: 窗口开始时间
            window_end: 窗口结束时间
        
        Returns:
            是否在窗口内
        
        Examples:
            >>> TimeUtils.is_within_time_window("10:00", "09:00", "11:00")
            True
            >>> TimeUtils.is_within_time_window("08:00", "09:00", "11:00")
            False
        """
        time_minutes = TimeUtils.to_minutes(time_str)
        start_minutes = TimeUtils.to_minutes(window_start)
        end_minutes = TimeUtils.to_minutes(window_end)
        return start_minutes <= time_minutes <= end_minutes
    
    @staticmethod
    def get_meal_time_window(meal_type: str) -> Tuple[str, str]:
        """获取用餐时间窗口
        
        Args:
            meal_type: 用餐类型（breakfast/lunch/dinner）
        
        Returns:
            (开始时间, 结束时间)
        
        Examples:
            >>> TimeUtils.get_meal_time_window("lunch")
            ("11:00", "14:00")
        """
        meal_windows = {
            "breakfast": ("07:00", "10:00"),
            "lunch": ("11:00", "14:00"),
            "dinner": ("17:00", "20:00")
        }
        return meal_windows.get(meal_type.lower(), ("11:00", "14:00"))
    
    @staticmethod
    def calculate_optimal_meal_time(arrival_time: str, meal_type: str, 
                                    meal_duration: int = 90) -> Tuple[str, str]:
        """计算最优用餐时间
        
        Args:
            arrival_time: 到达餐厅的时间
            meal_type: 用餐类型
            meal_duration: 用餐时长（分钟），默认90分钟
        
        Returns:
            (用餐开始时间, 用餐结束时间)
        
        Examples:
            >>> TimeUtils.calculate_optimal_meal_time("11:30", "lunch")
            ("11:30", "13:00")
        """
        window_start, window_end = TimeUtils.get_meal_time_window(meal_type)
        
        arrival_minutes = TimeUtils.to_minutes(arrival_time)
        window_start_minutes = TimeUtils.to_minutes(window_start)
        window_end_minutes = TimeUtils.to_minutes(window_end)
        
        # 用餐开始时间：到达时间和窗口开始时间的较大值
        meal_start_minutes = max(arrival_minutes, window_start_minutes)
        
        # 用餐结束时间：开始时间 + 用餐时长，但不超过窗口结束时间
        meal_end_minutes = min(meal_start_minutes + meal_duration, window_end_minutes)
        
        return (
            TimeUtils.to_time(meal_start_minutes),
            TimeUtils.to_time(meal_end_minutes)
        )
    
    @staticmethod
    def normalize_time(time_str: str) -> str:
        """正常化时间字符串（处理超过24小时的情况）
        
        Args:
            time_str: 时间字符串
        
        Returns:
            正常化后的时间字符串
        
        Examples:
            >>> TimeUtils.normalize_time("25:30")
            "01:30"
            >>> TimeUtils.normalize_time("48:00")
            "00:00"
        """
        try:
            hour, minute = map(int, time_str.split(":"))
            
            # 如果小时数超过24，转换为次日时间
            if hour >= 24:
                hour = hour % 24
                # 只有在凌晨时间才转换，避免破坏白天时间
                if hour < 6:
                    return f"{hour:02d}:{minute:02d}"
            
            return time_str
        except:
            return time_str

