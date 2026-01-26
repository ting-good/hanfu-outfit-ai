import openmeteo_requests
import requests_cache
from retry_requests import retry
import pandas as pd
from datetime import datetime, timezone
import json

def get_today_hourly_weather(latitude, longitude):
    """
    获取指定经纬度所在地的当天每小时天气数据。
    返回格式符合用户指定的JSON结构。
    """
    # 1. 创建带缓存和重试机制的客户端 (推荐)
    cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)

    # 2. 设置API参数
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        # 请求每小时数据变量（按需增删，顺序对应下方解析）
        "hourly": [
            "weather_code",
            "temperature_2m",
            "apparent_temperature",
            "rain",
            "showers",
            "wind_speed_10m"
        ],
        # 请求每日统计变量，用于生成最终汇总JSON
        "daily": [
            "weather_code",
            "temperature_2m_min",
            "apparent_temperature_min",
            "apparent_temperature_max",
            "wind_speed_10m_max",
            "rain_sum",
            "showers_sum"
        ],
        "timezone": "auto",  # 自动使用当地时区
        "forecast_days": 2   # 获取今天和明天，确保包含完整的今天数据
    }

    # 3. 发起请求
    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]  # 取第一个位置（用户所在位置）的数据

    # 4. 处理每小时数据 (构建当天每小时数据列表)
    hourly = response.Hourly()
    hourly_data = {
        "time": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit='s', utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit='s', utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive='left'
        ),
        "weather_code": hourly.Variables(0).ValuesAsNumpy(),
        "temperature_2m": hourly.Variables(1).ValuesAsNumpy(),
        "apparent_temperature": hourly.Variables(2).ValuesAsNumpy(),
        "rain": hourly.Variables(3).ValuesAsNumpy(),
        "showers": hourly.Variables(4).ValuesAsNumpy(),
        "wind_speed_10m": hourly.Variables(5).ValuesAsNumpy()
    }
    hourly_df = pd.DataFrame(data=hourly_data)

    # 5. 筛选出“今天”的数据
    today_date = datetime.now(timezone.utc).date()
    # 确保时间列为datetime类型并转换日期用于比较
    hourly_df['date_only'] = pd.to_datetime(hourly_df['time']).dt.date
    today_hourly_df = hourly_df[hourly_df['date_only'] == today_date].copy()
    today_hourly_df.drop('date_only', axis=1, inplace=True)  # 删除临时列
    # 重置索引，使输出更整洁
    today_hourly_df.reset_index(drop=True, inplace=True)

    # 6. 处理每日数据 (用于生成你提供的汇总JSON格式)
    daily = response.Daily()
    daily_data = {
        "time": pd.date_range(
            start=pd.to_datetime(daily.Time(), unit='s', utc=True),
            end=pd.to_datetime(daily.TimeEnd(), unit='s', utc=True),
            freq=pd.Timedelta(seconds=daily.Interval()),
            inclusive='left'
        ),
        "weather_code": daily.Variables(0).ValuesAsNumpy(),
        "temperature_2m_min": daily.Variables(1).ValuesAsNumpy(),
        "apparent_temperature_min": daily.Variables(2).ValuesAsNumpy(),
        "apparent_temperature_max": daily.Variables(3).ValuesAsNumpy(),
        "wind_speed_10m_max": daily.Variables(4).ValuesAsNumpy(),
        "rain_sum": daily.Variables(5).ValuesAsNumpy(),
        "showers_sum": daily.Variables(6).ValuesAsNumpy()
    }
    daily_df = pd.DataFrame(data=daily_data)

    # 7. 构建最终返回结果
    # 当天汇总数据 (取每日数据的第一行，即今天)
    today_summary = daily_df.iloc[0]

    result = {
        "latitude": response.Latitude(),
        "longitude": response.Longitude(),
        "date": today_summary['time'].strftime("%Y-%m-%d 00:00:00+00:00"),  # 格式化为当天起始
        "weather_code": float(today_summary['weather_code']),
        "rain_sum": float(today_summary['rain_sum']),
        "showers_sum": float(today_summary['showers_sum']),
        "temperature_2m_min": float(today_summary['temperature_2m_min']),
        "apparent_temperature_max": float(today_summary['apparent_temperature_max']),
        "apparent_temperature_min": float(today_summary['apparent_temperature_min']),
        "wind_speed_10m_max": float(today_summary['wind_speed_10m_max']),
        # 新增字段：包含当天所有小时数据的列表
        "hourly_data": today_hourly_df.to_dict(orient='records')
    }

    return result

if __name__ == "__main__":
    # 需要输入精度维度
    latitude = 39.9042
    longitude = 116.4074

    print("正在获取北京当天每小时天气数据...")
    weather_result = get_today_hourly_weather(latitude, longitude)

    # 打印并保存结果
    print("\n当天天气汇总及每小时数据:")
    print(json.dumps(weather_result, indent=2, ensure_ascii=False, default=str))

    # 保存到文件
    with open('weather_data_today.json', 'w', encoding='utf-8') as f:
        json.dump(weather_result, f, indent=2, ensure_ascii=False, default=str)
    print("\n数据已保存到 weather_data_today.json")