### 3.1 上传服装图片

**POST** `/api/closet/item`

请求示例：

```json
{
  "image_base64": "...",
  "notes": "可选备注"
}
```

返回示例：

```json
{
    "item_id": "c_001",
    "name": "明制交领襦裙-海棠春",
    "is_hanfu":True
    "category": "上衣",
    "sub_category": "上襦",
    "color": ["粉色", "金线"],
	"material": ["锦缎"],
    "image_url": "https://cdn.example.com/c\_001.jpg",
    "describe":"这是一件....",
	"top_detail": {
      "neckline": "交领",
      "sleeve_type": "广袖",
      "length": "中长",
      "fit": "宽松"
     },          
  	"bottom_detail": null,
	/*{
      "bottom_type": "裙",
      "waist_type": "高腰",
      "length": "及踝",
      "skirt_structure": "马面"
    }*/
  	"outer_detail": null,
	/*{
      "outer_type": "披风",
      "collar_type": "立领",
      "thickness": "中等",
      "closure": "系带"
    }*/
  	"dress_detail": null,
	/*{
      "neckline": "圆领",
      "sleeve_type": "短袖",
      "waist_type": "收腰",
      "skirt_structure": "A字",
      "length": "及膝"
    }*/
    "hanfu_detail": {
    "dynasty_style": "明",
    "fabric_craft": "提花",
    "pattern_theme": "海棠纹"
  },
	"culture_links": [
     {
       "culture_id": "CUL0012",
       "title": "交领右衽",
       "summary": "汉服典型领型结构"
     }
  ]
}
```



### 3.2 查看衣橱列表

**GET** `/api/closet/list`

请求示例：

```json
{
  "page": 1,
  "page_size": 20,
  "filter_category": "上衣"  // 可选
}
```

返回示例：

```json
{
"items": [
{
  "item_id": "c_001",
  "category": "上衣",
  "sub_category": "上襦",
  "color": ["粉色", "金线"],
  "image_url": "https://cdn.example.com/c\_001.jpg",
  "describe":"这是一件...."
},
{
  "item_id": "c_002",
  "category": "下装",
  "sub_category": "上襦",
  "color": ["粉色", "金线"],
  "image_url": "https://cdn.example.com/c\_002.jpg",
  "describe":"这是一件...."
}
],
"total": 45
}
```

### 3.3 删除衣橱服装

**DELETE** `/api/closet/item/{item_id}`

### 获取衣服详情

**GET** `/api/closet/item/{item_id}`

### 获取文化卡片

`GET /culture/{culture_id}`

```json
{
"culture_id": "CUL0012",
  "title": "交领右衽",
  "category": "形制",
  "summary": "汉服最典型的领型结构，衣襟右搭左，象征华夏正统服制。",
  "content": "交领右衽起源于先秦时期......",
  "images": ["jlry.jpg"],
  "tags": ["交领", "领型", "汉服结构"],
  "dynasty_related": ["汉", "唐", "明"]
}
```

## 