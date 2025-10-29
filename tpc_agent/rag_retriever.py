"""
RAG知识库检索器
用于从database中检索相关的旅游信息，包括景点、餐厅、住宿、交通等
"""
import os
import sys
import json
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import pickle

# 添加路径
project_root_path = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if project_root_path not in sys.path:
    sys.path.insert(0, project_root_path)

from environment.tools.attractions.apis import Attractions
from environment.tools.restaurants.apis import Restaurants
from environment.tools.accommodations.apis import Accommodations
from environment.tools.intercity_transport.apis import IntercityTransport
from environment.tools.transportation.apis import Transportation


class RAGRetriever:
    """RAG知识库检索器"""
    
    def __init__(self, 
                 embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                 cache_dir: str = None):
        """
        初始化RAG检索器
        
        Args:
            embedding_model: 嵌入模型名称
            cache_dir: 缓存目录
        """
        self.embedding_model_name = embedding_model
        self.cache_dir = cache_dir or os.path.join(project_root_path, "cache", "rag")
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # 初始化嵌入模型 - 优先使用本地模型
        self.embedding_model = None
        
        # 尝试本地模型路径
        local_model_paths = [
            os.path.join(project_root_path, "chinatravel", "local_llm", "sentence-transformers", "paraphrase-multilingual-MiniLM-L12-v2"),
            os.path.join(project_root_path, "cache", "models", "sentence-transformers", "paraphrase-multilingual-MiniLM-L12-v2"),
            # 添加更多可能的本地路径
        ]
        
        # 首先尝试本地路径
        for local_path in local_model_paths:
            if os.path.exists(local_path):
                try:
                    print(f"尝试从本地路径加载嵌入模型: {local_path}")
                    self.embedding_model = SentenceTransformer(local_path, local_files_only=True)
                    print("成功从本地加载嵌入模型")
                    break
                except Exception as e:
                    print(f"从本地路径加载失败: {e}")
                    continue
        
        # 如果本地加载失败，尝试在线加载（但禁用自动下载）
        if self.embedding_model is None:
            try:
                print(f"尝试加载嵌入模型: {embedding_model}")
                # 使用本地文件优先，避免网络请求
                self.embedding_model = SentenceTransformer(embedding_model, local_files_only=True)
                print("成功加载嵌入模型")
            except Exception as e:
                print(f"加载嵌入模型失败: {e}")
                print("尝试使用备用模型...")
                try:
                    # 尝试备用模型
                    self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
                    print("成功加载备用嵌入模型")
                except Exception as e2:
                    print(f"备用模型也失败: {e2}")
                    print("跳过嵌入模型初始化，使用简化的交通数据加载...")
                    self.embedding_model = None
        
        # 初始化数据API
        self.attractions_api = Attractions()
        self.restaurants_api = Restaurants()
        self.accommodations_api = Accommodations()
        self.intercity_transport_api = IntercityTransport()
        self.transportation_api = Transportation()
        
        # 城市列表
        self.cities = ["北京", "上海", "南京", "苏州", "杭州", "深圳", "成都", "武汉", "广州", "重庆"]
        
        # 初始化知识库
        self.knowledge_base = {}
        self.embeddings = {}
        self.faiss_indexes = {}
        
        self._build_knowledge_base()
    
    def _build_knowledge_base(self):
        """构建知识库"""
        print("正在构建RAG知识库...")
        
        # 如果没有嵌入模型，只构建基础交通数据
        if self.embedding_model is None:
            print("嵌入模型不可用，仅构建基础交通数据...")
            self._build_transport_kb()
            print("基础知识库构建完成")
            return
        
        # 检查是否有缓存
        cache_file = os.path.join(self.cache_dir, "knowledge_base.pkl")
        embeddings_file = os.path.join(self.cache_dir, "embeddings.pkl")
        
        if os.path.exists(cache_file) and os.path.exists(embeddings_file):
            print("从缓存加载知识库...")
            try:
                with open(cache_file, 'rb') as f:
                    self.knowledge_base = pickle.load(f)
                with open(embeddings_file, 'rb') as f:
                    self.embeddings = pickle.load(f)
                self._build_faiss_indexes()
                print("知识库加载完成")
                return
            except Exception as e:
                print(f"加载缓存失败: {e}, 重新构建知识库")
        
        # 构建景点知识库
        self._build_attractions_kb()
        
        # 构建餐厅知识库
        self._build_restaurants_kb()
        
        # 构建住宿知识库
        self._build_accommodations_kb()
        
        # 构建交通知识库
        self._build_transport_kb()
        
        # 生成嵌入向量
        self._generate_embeddings()
        
        # 构建FAISS索引
        self._build_faiss_indexes()
        
        # 保存缓存
        self._save_cache()
        
        print("知识库构建完成")
    
    def _build_attractions_kb(self):
        """构建景点知识库"""
        print("构建景点知识库...")
        self.knowledge_base['attractions'] = {}
        
        for city in self.cities:
            city_attractions = []
            try:
                df = self.attractions_api.data[city]
                for _, row in df.iterrows():
                    attraction_info = {
                        'id': row['id'],
                        'name': row['name'],
                        'type': row['type'],
                        'city': city,
                        'lat': row['lat'],
                        'lon': row['lon'],
                        'opentime': row['opentime'],
                        'endtime': row['endtime'],
                        'price': row['price'],
                        'recommendmintime': row['recommendmintime'],
                        'recommendmaxtime': row['recommendmaxtime'],
                        'text': f"{city}的{row['name']}是一个{row['type']}，开放时间{row['opentime']}-{row['endtime']}，门票价格{row['price']}元，建议游玩时间{row['recommendmintime']}-{row['recommendmaxtime']}小时"
                    }
                    city_attractions.append(attraction_info)
                self.knowledge_base['attractions'][city] = city_attractions
            except Exception as e:
                print(f"构建{city}景点知识库失败: {e}")
                self.knowledge_base['attractions'][city] = []
    
    def _build_restaurants_kb(self):
        """构建餐厅知识库"""
        print("构建餐厅知识库...")
        self.knowledge_base['restaurants'] = {}
        
        for city in self.cities:
            city_restaurants = []
            try:
                df = self.restaurants_api.data[city]
                for _, row in df.iterrows():
                    restaurant_info = {
                        'id': row['id'],
                        'name': row['name'],
                        'city': city,
                        'lat': row['lat'],
                        'lon': row['lon'],
                        'price': row['price'],
                        'cuisine': row['cuisine'],
                        'opentime': row['opentime'],
                        'endtime': row['endtime'],
                        'recommendedfood': row.get('recommendedfood', ''),
                        'text': f"{city}的{row['name']}是一家{row['cuisine']}餐厅，人均消费{row['price']}元，营业时间{row['opentime']}-{row['endtime']}，推荐菜品：{row.get('recommendedfood', '暂无')}"
                    }
                    city_restaurants.append(restaurant_info)
                self.knowledge_base['restaurants'][city] = city_restaurants
            except Exception as e:
                print(f"构建{city}餐厅知识库失败: {e}")
                self.knowledge_base['restaurants'][city] = []
    
    def _build_accommodations_kb(self):
        """构建住宿知识库"""
        print("构建住宿知识库...")
        self.knowledge_base['accommodations'] = {}
        
        for city in self.cities:
            city_accommodations = []
            try:
                df = self.accommodations_api.data[city]
                for _, row in df.iterrows():
                    accommodation_info = {
                        'id': row['id'],
                        'name': row['name'],
                        'city': city,
                        'lat': row['lat'],
                        'lon': row['lon'],
                        'price': row['price'],
                        'numbed': row['numbed'],
                        'featurehoteltype': row.get('featurehoteltype', ''),
                        'text': f"{city}的{row['name']}酒店，价格{row['price']}元/晚，{row['numbed']}床房型，特色：{row.get('featurehoteltype', '无特殊特色')}"
                    }
                    city_accommodations.append(accommodation_info)
                self.knowledge_base['accommodations'][city] = city_accommodations
            except Exception as e:
                print(f"构建{city}住宿知识库失败: {e}")
                self.knowledge_base['accommodations'][city] = []
    
    def _build_transport_kb(self):
        """构建交通知识库"""
        print("构建交通知识库...")
        self.knowledge_base['transport'] = {
            'airplane': [],
            'train': {}
        }
        
        # 航班信息
        try:
            airplane_file = os.path.join(project_root_path, "chinatravel/environment/database/intercity_transport/airplane.jsonl")
            if os.path.exists(airplane_file):
                with open(airplane_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        flight_data = json.loads(line.strip())
                        flight_info = {
                            'FlightID': flight_data['FlightID'],
                            'From': flight_data['From'],
                            'To': flight_data['To'],
                            'BeginTime': flight_data['BeginTime'],
                            'EndTime': flight_data['EndTime'],
                            'Duration': flight_data['Duration'],
                            'Cost': flight_data['Cost'],
                            'text': f"航班{flight_data['FlightID']}从{flight_data['From']}到{flight_data['To']}，起飞时间{flight_data['BeginTime']}，到达时间{flight_data['EndTime']}，飞行时长{flight_data['Duration']}小时，价格{flight_data['Cost']}元"
                        }
                        self.knowledge_base['transport']['airplane'].append(flight_info)
        except Exception as e:
            print(f"构建航班知识库失败: {e}")
        
        # 火车信息
        try:
            train_dir = os.path.join(project_root_path, "chinatravel/environment/database/intercity_transport/train")
            if os.path.exists(train_dir):
                for filename in os.listdir(train_dir):
                    if filename.endswith('.json'):
                        filepath = os.path.join(train_dir, filename)
                        with open(filepath, 'r', encoding='utf-8') as f:
                            train_data = json.load(f)
                            route_key = filename.replace('.json', '')
                            self.knowledge_base['transport']['train'][route_key] = []
                            
                            for train in train_data:
                                train_info = {
                                    'TrainID': train['TrainID'],
                                    'TrainType': train.get('TrainType', ''),
                                    'From': train['From'],
                                    'To': train['To'],
                                    'BeginTime': train['BeginTime'],
                                    'EndTime': train['EndTime'],
                                    'Duration': train['Duration'],
                                    'Cost': train['Cost'],
                                    'type': 'train',
                                    'text': f"火车{train['TrainID']}({train.get('TrainType', '')})从{train['From']}到{train['To']}，发车时间{train['BeginTime']}，到达时间{train['EndTime']}，行程时长{train['Duration']}小时，价格{train['Cost']}元"
                                }
                                self.knowledge_base['transport']['train'][route_key].append(train_info)
                print(f"成功加载{len(self.knowledge_base['transport']['train'])}条火车路线数据")
        except Exception as e:
            print(f"构建火车知识库失败: {e}")
    
    def _generate_embeddings(self):
        """生成嵌入向量"""
        if self.embedding_model is None:
            print("跳过嵌入向量生成（模型不可用）")
            return
            
        print("生成嵌入向量...")
        
        # 为每个类别生成嵌入
        for category in ['attractions', 'restaurants', 'accommodations']:
            self.embeddings[category] = {}
            for city in self.cities:
                if city in self.knowledge_base[category]:
                    texts = [item['text'] for item in self.knowledge_base[category][city]]
                    if texts:
                        embeddings = self.embedding_model.encode(texts)
                        self.embeddings[category][city] = embeddings
                    else:
                        self.embeddings[category][city] = np.array([])
        
        # 交通嵌入
        self.embeddings['transport'] = {}
        
        # 航班嵌入
        if self.knowledge_base['transport']['airplane']:
            texts = [item['text'] for item in self.knowledge_base['transport']['airplane']]
            self.embeddings['transport']['airplane'] = self.embedding_model.encode(texts)
        else:
            self.embeddings['transport']['airplane'] = np.array([])
        
        # 火车嵌入
        self.embeddings['transport']['train'] = {}
        for route, trains in self.knowledge_base['transport']['train'].items():
            if trains:
                texts = [item['text'] for item in trains]
                self.embeddings['transport']['train'][route] = self.embedding_model.encode(texts)
            else:
                self.embeddings['transport']['train'][route] = np.array([])
    
    def _build_faiss_indexes(self):
        """构建FAISS索引"""
        if self.embedding_model is None:
            print("跳过FAISS索引构建（模型不可用）")
            return
            
        print("构建FAISS索引...")
        
        # 为每个类别构建索引
        for category in ['attractions', 'restaurants', 'accommodations']:
            self.faiss_indexes[category] = {}
            for city in self.cities:
                if city in self.embeddings[category] and len(self.embeddings[category][city]) > 0:
                    embeddings = self.embeddings[category][city]
                    dimension = embeddings.shape[1]
                    index = faiss.IndexFlatIP(dimension)  # 使用内积相似度
                    # 归一化嵌入向量
                    faiss.normalize_L2(embeddings)
                    index.add(embeddings.astype('float32'))
                    self.faiss_indexes[category][city] = index
        
        # 交通索引
        self.faiss_indexes['transport'] = {}
        
        # 航班索引
        if len(self.embeddings['transport']['airplane']) > 0:
            embeddings = self.embeddings['transport']['airplane']
            dimension = embeddings.shape[1]
            index = faiss.IndexFlatIP(dimension)
            faiss.normalize_L2(embeddings)
            index.add(embeddings.astype('float32'))
            self.faiss_indexes['transport']['airplane'] = index
        
        # 火车索引
        self.faiss_indexes['transport']['train'] = {}
        for route, embeddings in self.embeddings['transport']['train'].items():
            if len(embeddings) > 0:
                dimension = embeddings.shape[1]
                index = faiss.IndexFlatIP(dimension)
                faiss.normalize_L2(embeddings)
                index.add(embeddings.astype('float32'))
                self.faiss_indexes['transport']['train'][route] = index
    
    def _save_cache(self):
        """保存缓存"""
        try:
            cache_file = os.path.join(self.cache_dir, "knowledge_base.pkl")
            embeddings_file = os.path.join(self.cache_dir, "embeddings.pkl")
            
            with open(cache_file, 'wb') as f:
                pickle.dump(self.knowledge_base, f)
            with open(embeddings_file, 'wb') as f:
                pickle.dump(self.embeddings, f)
            
            print("知识库缓存保存成功")
        except Exception as e:
            print(f"保存缓存失败: {e}")
    
    def search_attractions(self, query: str, city: str = None, top_k: int = 5) -> List[Dict]:
        """搜索景点"""
        results = []
        
        # 生成查询嵌入
        query_embedding = self.embedding_model.encode([query])
        faiss.normalize_L2(query_embedding)
        
        cities_to_search = [city] if city else self.cities
        
        for search_city in cities_to_search:
            if (search_city in self.faiss_indexes['attractions'] and 
                search_city in self.knowledge_base['attractions']):
                
                index = self.faiss_indexes['attractions'][search_city]
                scores, indices = index.search(query_embedding.astype('float32'), 
                                             min(top_k, index.ntotal))
                
                for score, idx in zip(scores[0], indices[0]):
                    if idx < len(self.knowledge_base['attractions'][search_city]):
                        result = self.knowledge_base['attractions'][search_city][idx].copy()
                        result['score'] = float(score)
                        results.append(result)
        
        # 按分数排序并返回top_k
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_k]
    
    def search_restaurants(self, query: str, city: str = None, top_k: int = 5) -> List[Dict]:
        """搜索餐厅"""
        results = []
        
        query_embedding = self.embedding_model.encode([query])
        faiss.normalize_L2(query_embedding)
        
        cities_to_search = [city] if city else self.cities
        
        for search_city in cities_to_search:
            if (search_city in self.faiss_indexes['restaurants'] and 
                search_city in self.knowledge_base['restaurants']):
                
                index = self.faiss_indexes['restaurants'][search_city]
                scores, indices = index.search(query_embedding.astype('float32'), 
                                             min(top_k, index.ntotal))
                
                for score, idx in zip(scores[0], indices[0]):
                    if idx < len(self.knowledge_base['restaurants'][search_city]):
                        result = self.knowledge_base['restaurants'][search_city][idx].copy()
                        result['score'] = float(score)
                        results.append(result)
        
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_k]
    
    def search_accommodations(self, query: str, city: str = None, top_k: int = 5) -> List[Dict]:
        """搜索住宿"""
        results = []
        
        query_embedding = self.embedding_model.encode([query])
        faiss.normalize_L2(query_embedding)
        
        cities_to_search = [city] if city else self.cities
        
        for search_city in cities_to_search:
            if (search_city in self.faiss_indexes['accommodations'] and 
                search_city in self.knowledge_base['accommodations']):
                
                index = self.faiss_indexes['accommodations'][search_city]
                scores, indices = index.search(query_embedding.astype('float32'), 
                                             min(top_k, index.ntotal))
                
                for score, idx in zip(scores[0], indices[0]):
                    if idx < len(self.knowledge_base['accommodations'][search_city]):
                        result = self.knowledge_base['accommodations'][search_city][idx].copy()
                        result['score'] = float(score)
                        results.append(result)
        
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_k]
    
    def search_transport(self, query: str, start_city: str = None, end_city: str = None, transport_type: str = None, top_k: int = 5) -> List[Dict]:
        """搜索交通 - 支持直接指定城市"""
        results = []
        
        # 如果直接提供了城市信息，优先使用
        if start_city and end_city:
            return self._search_transport_by_cities(start_city, end_city, transport_type, top_k)
        
        # 否则从查询中提取城市信息
        return self._search_transport_by_keywords(query, transport_type, top_k)
    
    def _search_transport_by_keywords(self, query: str, transport_type: str = None, top_k: int = 5) -> List[Dict]:
        """通过关键词搜索交通（备用方案）"""
        results = []
        
        # 提取城市名称
        cities = ["成都", "上海", "北京", "南京", "杭州", "广州", "深圳", "苏州", "武汉", "重庆"]
        start_city = None
        end_city = None
        
        for city in cities:
            if city in query:
                if start_city is None:
                    start_city = city
                elif end_city is None and city != start_city:
                    end_city = city
        
        # 搜索火车
        if transport_type is None or transport_type == 'train':
            if start_city and end_city:
                route_key = f"from_{start_city}_to_{end_city}"
                if route_key in self.knowledge_base['transport']['train']:
                    for train in self.knowledge_base['transport']['train'][route_key][:top_k]:
                        result = train.copy()
                        result['score'] = 1.0  # 精确匹配给高分
                        results.append(result)
        
        # 搜索航班
        if transport_type is None or transport_type == 'airplane':
            for flight in self.knowledge_base['transport']['airplane']:
                if (start_city and start_city in flight['From']) and (end_city and end_city in flight['To']):
                    result = flight.copy()
                    result['score'] = 1.0
                    results.append(result)
                    if len(results) >= top_k:
                        break
        
        return results[:top_k]
    
    def _search_transport_by_cities(self, start_city: str, end_city: str, transport_type: str = None, top_k: int = 5) -> List[Dict]:
        """直接根据城市搜索交通"""
        results = []
        
        # 搜索火车
        if transport_type is None or transport_type == 'train':
            route_key = f"from_{start_city}_to_{end_city}"
            if route_key in self.knowledge_base['transport']['train']:
                for train in self.knowledge_base['transport']['train'][route_key][:top_k]:
                    result = train.copy()
                    result['score'] = 1.0  # 精确匹配给高分
                    results.append(result)
        
        # 搜索航班
        if transport_type is None or transport_type == 'airplane':
            for flight in self.knowledge_base['transport']['airplane']:
                # 检查城市名是否在机场名中
                if (start_city in flight['From'] and end_city in flight['To']):
                    result = flight.copy()
                    result['score'] = 1.0
                    results.append(result)
                    if len(results) >= top_k:
                        break
        
        return results[:top_k]
    
    def load_transport_direct(self, start_city: str, end_city: str) -> Dict[str, List[Dict]]:
        """直接加载指定路线的交通数据"""
        import os
        import json
        
        transport_data = {
            'trains': [],
            'flights': []
        }
        
        try:
            # 获取当前工作目录作为根路径
            current_dir = os.getcwd()
            
            # 加载火车数据
            train_file = os.path.join(current_dir, 
                                    f"chinatravel/environment/database/intercity_transport/train/from_{start_city}_to_{end_city}.json")
            
            if os.path.exists(train_file):
                with open(train_file, 'r', encoding='utf-8') as f:
                    train_data = json.load(f)
                    for train in train_data:
                        train_info = {
                            'TrainID': train['TrainID'],
                            'TrainType': train.get('TrainType', ''),
                            'From': train['From'],
                            'To': train['To'],
                            'BeginTime': train['BeginTime'],
                            'EndTime': train['EndTime'],
                            'Duration': train['Duration'],
                            'Cost': train['Cost'],
                            'type': 'train'
                        }
                        transport_data['trains'].append(train_info)
            
            # 加载航班数据
            flight_file = os.path.join(current_dir, 
                                     "chinatravel/environment/database/intercity_transport/airplane.jsonl")
            
            if os.path.exists(flight_file):
                with open(flight_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():  # 跳过空行
                            flight = json.loads(line.strip())
                            # 检查是否是对应路线的航班
                            if start_city in flight['From'] and end_city in flight['To']:
                                flight_info = {
                                    'FlightID': flight['FlightID'],
                                    'From': flight['From'],
                                    'To': flight['To'],
                                    'BeginTime': flight['BeginTime'],
                                    'EndTime': flight['EndTime'],
                                    'Duration': flight['Duration'],
                                    'Cost': flight['Cost'],
                                    'type': 'airplane'
                                }
                                transport_data['flights'].append(flight_info)
            
            print(f"直接加载交通数据: {len(transport_data['trains'])}条火车, {len(transport_data['flights'])}条航班")
            
        except Exception as e:
            print(f"直接加载交通数据失败: {e}")
            import traceback
            traceback.print_exc()
        
        return transport_data
    
    def search_all(self, query: str, city: str = None, top_k: int = 3) -> Dict[str, List[Dict]]:
        """搜索所有类别"""
        return {
            'attractions': self.search_attractions(query, city, top_k),
            'restaurants': self.search_restaurants(query, city, top_k),
            'accommodations': self.search_accommodations(query, city, top_k),
            'transport': self.search_transport(query, top_k=top_k)
        }


if __name__ == "__main__":
    # 测试RAG检索器
    retriever = RAGRetriever()
    
    # 测试搜索
    print("测试景点搜索:")
    results = retriever.search_attractions("历史古迹 故宫", "北京", 3)
    for result in results:
        print(f"- {result['name']}: {result['score']:.3f}")
    
    print("\n测试餐厅搜索:")
    results = retriever.search_restaurants("川菜 火锅", "成都", 3)
    for result in results:
        print(f"- {result['name']}: {result['score']:.3f}")
    
    print("\n测试交通搜索:")
    results = retriever.search_transport("北京到上海", top_k=3)
    for result in results:
        print(f"- {result.get('FlightID', result.get('TrainID', 'Unknown'))}: {result['score']:.3f}")
