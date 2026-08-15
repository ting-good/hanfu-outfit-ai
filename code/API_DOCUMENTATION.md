# AI造型顾问 - 后端API文档 

## 1. 认证

所有需要用户身份认证的API请求（如获取/删除历史记录），均需在HTTP请求头中携带 `Authorization` 字段，其值为用户的认证令牌 (Token)。

`Authorization: Bearer <Your-JWT-Token>`

## 2. AI对话相关API

### 2.1 获取AI推荐

- **路由:** `POST /api/ai/suggestions`

- **请求体 (Request Body):**

  - `conversationId`，用于在已存在的对话中追问。**如果是新对话，则省略此字段。**

    ```json
    {
      "conversationId": "conv-12345-abcde", // 可选
      "prompt": "那换成宋代的呢？"
    }
    ```

    > 问一下zxt天气的数据是用户写在prompt里还是单独获取跟prompt一起传

- **响应体 (Response Body):**

  - **情况一：AI返回纯文本消息**(如在思考或追问用户)

    ```json
    {
      "type": "TEXT",
      "text": "当然，宋代服饰以简约、雅致著称，您更偏爱哪种风格呢？是温婉的襦裙还是大方的褙子？"
    }
    ```

  - **情况二：AI返回推荐卡片**

    - `newHistoryEntry` 仅在创建**新对话**时返回。

    ```json
    {
      "type": "SUGGESTION",
      "conversationId": "conv-xyz-78901",
      "newHistoryEntry": {          // 仅在创建新对话的第一条推荐时返回
          "historyId": "conv-xyz-78901",
          "title": "明代茶会着装探讨",
          "date": "2023-10-27"
      },
      "suggestionData": {
        "suggestionId": "sugg-ming-tea-001",
        "introText": "茶会重在静心与雅致。我为您挑选了一套符合明代文人审美的着装。",
        "imageUrl": "https://your-cdn.com/images/hanfu_image.png",
        "tag": "明朝",
        "title": "雅致明风茶会套装",
        "description": "这套服装以青瓷丝绸的交领袍为特色，象征着茶道的纯净精神。"
      }
    }
    ```

## 3. 服饰详情API

- ### 3.1 获取服饰详情

  当用户点击推荐卡片上的“查看详情”时，客户端调用此接口获取详情页的全部内容。

  - **路由:** `GET /api/suggestions/{suggestionId}`

  - **URL参数:**

    - `suggestionId` (string, required): 从AI推荐卡片中获取的唯一ID。

  - **响应体 (Response Body):**

    ```json
    {
      "outfitName": "雅致明风茶会套装",//即title
      "outfitDescription": "这套服装以青瓷丝绸的交领袍为特色，象征着茶道的纯净精神。",//即description
      "aiExplanation": "茶会重在静心与雅致。我为您挑选了一套符合明代文人审美的着装。",
      "infoCards": [
        { "title": "材质", "value": "丝绸" },
        { "title": "纹样", "value": "云凤纹" },
        { "title": "朝代", "value": "明" }
      ],
      "heritageContent": {
        "title": "明式衣冠考",
        "subtitle": "明代服饰解析",
        "quote": ["礼义之始，在于正容体，", "齐颜色，顺辞令。"],
        "quoteSource": "《礼记·冠义》",
        "vernacularTitle": "解读",
        "paragraphs": [
          "明代服饰制度，是对华夏传统礼制的集大成总结...",
          "“正容体”是礼之根本..."
        ],
        "highlightedTerm": "“正容体”",
        "highlightedParagraphIndex": 1
      },
      "backgroundImageUrl": "https://your-cdn.com/images/detail_background.png"
    }
    ```

## 4. 对话与历史API（这个先不搞也没事）

### 4.1 获取指定对话的聊天记录 

当用户点击历史记录条目时，客户端调用此接口获取完整的聊天消息。

- **路由:** `GET /api/conversations/{conversationId}`

- **认证:** 需要

- **URL参数:**

  - `conversationId` (string, required): 要获取的对话的唯一ID。

- **响应体 (Response Body):**

  - 返回一个包含所有消息的数组，**消息的顺序从旧到新**。

  ```json
  [
      {
          "isFromUser": false,
          "text": "您好！我是您的专属AI造型顾问...",
          "suggestionData": null
      },
      {
          "isFromUser": true,
          "text": "我明天要去参加一个茶会...",
          "suggestionData": null
      },
      {
          "isFromUser": false,
          "text": "",
          "suggestionData": {
              "suggestionId": "sugg-ming-tea-001",
              "introText": "茶会重在静心与雅致...",
              "imageUrl": "https://your-cdn.com/images/hanfu_image.png",
              "tag": "明朝",
              "title": "雅致明风茶会套装",
              "description": "这套服装以青瓷丝绸的交领袍为特色..."
          }
      }
  ]
  ```

### 4.2 获取历史记录列表

- **路由:** `GET /api/v1/history`

- **认证:** 需要

- **响应体 (Response Body):**

  - `historyId` 与 `conversationId` 保持一致。

  ```json
  [
    {
      "historyId": "conv-xyz-78901",
      "date": "2023-10-27",
      "title": "明代茶会着装探讨"
    },
    {
      "historyId": "conv-abc-12345",
      "date": "2023-10-26",
      "title": "中秋汉服造型"
    }
  ]
  ```

### 4.3 删除单条历史记录

当用户点击删除单个历史记录时调用。

- **路由:** `DELETE /api/v1/history/{historyId}`

- **认证:** 需要 (Authorization Header)

- **URL参数:**

  - `historyId` (string, required): 要删除的历史记录的唯一ID。

- **响应体 (Response Body):**

  - 成功时返回 `204 No Content` 或

    ```json
    {
      "status": "success",
      "message": "历史记录已删除。"
    }
    ```

### 4.4 清空所有历史记录

当用户点击“清空历史记录”按钮时调用。

- **路由:** `DELETE /api/v1/history`

- **认证:** 需要 (Authorization Header)

- **响应体 (Response Body):**

  - 成功时返回 `204 No Content` 或

    ```json
    {
      "status": "success",
      "message": "所有历史记录已清空。"
    }
    ```

