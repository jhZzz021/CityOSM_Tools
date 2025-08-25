# Population data is available from https://human-settlement.emergency.copernicus.eu/download.php?ds=pop
import os
import pickle
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from shapely.geometry import Point, mapping
import logging
import osmnx as ox
from tqdm import tqdm
import multiprocessing

# 启用 OSMnx 日志功能
logging.basicConfig(level=logging.INFO)
ox.settings.log_console = True  # 在控制台打印日志
ox.settings.use_cache = True    # 启用缓存

# 预定义标签分组
tag_groups = {
    'office_tags': [
        {"office": "government"}, {"office": "association"}, {"office": "company"},
        {"office": "consulting"}, {"office": "financial"}, {"office": "coworking"},
        {"office": "lawyer"}, {"office": "estate_agent"}, {"office": "insurance"},
        {"office": "telecommunication"}
    ],
    'sustenance_tags': [
        {"amenity": "restaurant"}, {"amenity": "cafe"}, {"amenity": "bar"},
        {"amenity": "pub"}, {"amenity": "fast_food"}
    ],
    'transportation_tags': [
        {"amenity": "bicycle_parking"}, {"railway": "subway_entrance"}, {"railway": "tram_stop"},
        {"public_transport": "platform", "bus": "yes"}, {"amenity": "bus_station"},
        {"highway": "bus_stop"}, {"amenity": "taxi"}, {"amenity": "ferry_terminal"},
        {"amenity": "parking"}, {"amenity": "parking_space"}
    ],
    'retail_tags': [
        {"shop": "convenience"}, {"shop": "supermarket"}, {"shop": "mall"},
        {"shop": "department_store"}, {"shop": "bakery"}, {"shop": "butcher"},
        {"shop": "clothes"}, {"shop": "hardware"}, {"shop": "furniture"}, {"shop": "electronics"}
    ],
    'leisure_tags': [
        {"leisure": "park"}, {"leisure": "sports_centre"}, {"leisure": "playground"},
        {"leisure": "stadium"}, {"leisure": "swimming_pool"}, {"leisure": "pitch"},
        {"leisure": "track"}, {"leisure": "fitness_centre"}, {"leisure": "garden"},
        {"leisure": "nature_reserve"}
    ],
    'residence_tags': [
        {"building": "residential"}, {"building": "house"}, {"building": "detached"},
        {"building": "apartments"}, {"building": "bungalow"}
    ]
}

# 所有标签的扁平列表，用于下载
all_tags_dl = [tag for group in tag_groups.values() for tag in group]

# 标签到类别的映射字典
tag_to_category = {}
for category, tags in tag_groups.items():
    for tag in tags:
        tag_to_category[tuple(tag.items())] = category  # 使用元组作为键，确保可哈希

def extract_coordinates(geom):
    """提取几何对象的 (lat, lng)，非Point取质心。"""
    if geom.geom_type == 'Point':
        return geom.y, geom.x
    else:
        centroid = geom.centroid
        return centroid.y, centroid.x

def load_city_boundary(target_city):
    """加载城市边界shapefile。"""
    read_path_zone = "01-input_trip_zone_map/"
    file_name_zone = f"bounding_box_{target_city}_optimized.shp"
    file_path_zone = os.path.join(read_path_zone, file_name_zone)
    try:
        return gpd.read_file(file_path_zone)
    except Exception as e:
        logging.error(f"Failed to load boundary for {target_city}: {e}")
        raise

def filter_od_data(target_city, zone_boundary):
    """读取并过滤OD数据到边界内。"""
    read_path_data = "01-input_trip_OD/"
    file_name_data = f"{target_city} trip_OD.csv"
    file_path_data = os.path.join(read_path_data, file_name_data)
    try:
        trip_data = pd.read_csv(file_path_data)
        trip_data['geometry'] = trip_data.apply(lambda row: Point(row['start_lng'], row['start_lat']), axis=1)
        trip_data_gdf = gpd.GeoDataFrame(trip_data, geometry='geometry', crs=zone_boundary.crs)
        zone_union = zone_boundary.unary_union
        return trip_data_gdf[trip_data_gdf.geometry.within(zone_union)].drop(columns='geometry')
    except Exception as e:
        logging.error(f"Failed to filter OD data for {target_city}: {e}")
        return pd.DataFrame()

def clip_population_raster(target_city, zone_boundary, tif_file):
    """裁剪人口栅格并计算总人口。"""
    try:
        with rasterio.open(tif_file) as src:
            zone = zone_boundary.to_crs(src.crs)
            zone_geom = [mapping(geom) for geom in zone['geometry']]
            zone_raster, zone_transform = mask(src, zone_geom, crop=True)
            zone_meta = src.meta.copy()
            zone_meta.update({"height": zone_raster.shape[1], "width": zone_raster.shape[2], "transform": zone_transform})

        output_tif = f"01-output_figure/{target_city}_raster.tif"
        with rasterio.open(output_tif, 'w', **zone_meta) as dest:
            dest.write(zone_raster)
        logging.info(f"Raster saved to: {output_tif}")

        with rasterio.open(output_tif) as src:
            zone_data = src.read(1)
            zone_population = np.nansum(zone_data[zone_data > 0])
        logging.info(f"Total population in {target_city}: {zone_population}")
        return zone_population
    except Exception as e:
        logging.error(f"Failed to clip raster for {target_city}: {e}")
        return 0

def download_road_network(target_city, zone_boundary):
    """下载并保存路网。"""
    try:
        zone_wgs84 = zone_boundary.to_crs(epsg=4326)
        zone_boundary_union = zone_wgs84.unary_union
        with tqdm(total=1, desc=f"Downloading road network for {target_city}") as pbar:
            G = ox.graph_from_polygon(zone_boundary_union, network_type='drive')
            pbar.update(1)
        output_pkl = f"01-output_road_network/{target_city}_road_network.pkl"
        with open(output_pkl, 'wb') as f:
            pickle.dump(G, f)
        logging.info(f"Road network saved to: {output_pkl}")
    except Exception as e:
        logging.error(f"Failed to download road network for {target_city}: {e}")

def download_and_process_pois(target_city, zone_boundary):
    """下载并处理POI。"""
    try:
        zone_boundary_wgs84 = zone_boundary.to_crs(epsg=4326)
        zone_union_wgs84 = zone_boundary_wgs84.unary_union
        all_pois = []
        # 批量下载POI：osmnx支持多标签，但为安全起见，分批处理
        batch_size = 10  # 每批10个标签，避免单次请求过大
        for i in tqdm(range(0, len(all_tags_dl), batch_size), desc="Downloading POIs batches"):
            batch_tags = all_tags_dl[i:i+batch_size]
            for tag in batch_tags:
                pois = ox.features_from_polygon(zone_union_wgs84, tags=tag)
                if not pois.empty:
                    columns_to_select = ["geometry"]
                    if "name" in pois.columns:
                        columns_to_select.append("name")
                    pois = pois[columns_to_select].copy()
                    pois["category"] = tag  # 直接存储字典
                    all_pois.append(pois)

        if all_pois:
            gdf_all_pois = gpd.pd.concat(all_pois, ignore_index=True)
        else:
            gdf_all_pois = gpd.GeoDataFrame(columns=["geometry", "name", "category"], crs="EPSG:4326")

        # 映射类别
        gdf_all_pois["tag_category"] = gdf_all_pois["category"].apply(
            lambda cat: tag_to_category.get(tuple(cat.items()), 'other')
        )

        # 提取坐标（矢量化）
        gdf_all_pois[['latitude', 'longitude']] = gdf_all_pois['geometry'].apply(extract_coordinates).apply(pd.Series)
        gdf_all_pois = gdf_all_pois.dropna(subset=['latitude', 'longitude'])
        gdf_all_pois['geometry'] = gdf_all_pois['geometry'].apply(
            lambda geom: geom if geom.geom_type == 'Point' else geom.centroid
        )

        poi_data_path = f"01-output_poi/{target_city}_poi.gpkg"
        if os.path.exists(poi_data_path):
            os.remove(poi_data_path)
        gdf_all_pois.to_file(poi_data_path, driver='GPKG')
        logging.info(f"POIs saved to: {poi_data_path}")
    except Exception as e:
        logging.error(f"Failed to process POIs for {target_city}: {e}")

def process_city_wrapper(args):
    """城市处理包装函数，用于并行。"""
    target_city, tif_file, max_time = args
    p = multiprocessing.Process(target=process_city, args=(target_city, tif_file))
    p.start()
    p.join(max_time)
    if p.is_alive():
        p.terminate()
        p.join()
        logging.warning(f"{target_city} took too long, skipped.")
        return False
    return True

def process_city(target_city, tif_file):
    """处理单个城市的核心函数。"""
    zone_boundary = load_city_boundary(target_city)
    filter_od_data(target_city, zone_boundary)  # 过滤OD，但未使用结果，可根据需要保存
    clip_population_raster(target_city, zone_boundary, tif_file)
    download_road_network(target_city, zone_boundary)
    download_and_process_pois(target_city, zone_boundary)
    logging.info(f"{target_city} processing done.")

def main():
    """主函数：并行处理城市。"""
    # 创建输出目录
    os.makedirs("01-output_figure", exist_ok=True)
    os.makedirs("01-output_road_network", exist_ok=True)
    os.makedirs("01-output_poi", exist_ok=True)

    city_name_df = pd.read_csv('city_group.csv')
    tif_file = 'GHS_POP_E2025_GLOBE_R2023A_4326_3ss_V1_0/GHS_POP_E2025_GLOBE_R2023A_4326_3ss_V1_0.tif'
    max_time = 15 * 60  # 15分钟

    # 检查输入文件
    if not os.path.exists(tif_file):
        raise FileNotFoundError(f"Population TIF file not found: {tif_file}")

    pool = multiprocessing.Pool(processes=multiprocessing.cpu_count() - 1)  # 并行进程池
    args_list = []
    for i in range(len(city_name_df)):
        target_city = city_name_df.iloc[i]['cityname']
        output_tif = f"01-output_figure/{target_city}_raster.tif"
        output_pkl = f"01-output_road_network/{target_city}_road_network.pkl"
        poi_data_path = f"01-output_poi/{target_city}_poi.gpkg"
        if os.path.exists(output_tif) and os.path.exists(output_pkl) and os.path.exists(poi_data_path):
            logging.info(f"All data for {target_city} already exist. Skipping.")
            continue
        args_list.append((target_city, tif_file, max_time))

    # 并行执行
    results = list(tqdm(pool.imap(process_city_wrapper, args_list), total=len(args_list), desc="Processing cities"))
    pool.close()
    pool.join()

    logging.info("All cities processed.")

if __name__ == "__main__":
    main()