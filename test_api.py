import requests
import json

text = """人工智能是计算机科学的一个分支，它企图了解智能的实质，并生产出一种新的能以人类智能相似的方式做出反应的智能机器。该领域的研究包括机器人、语言识别、图像识别、自然语言处理和专家系统等。人工智能从诞生以来，理论和技术日益成熟，应用领域也不断扩大。可以设想，未来人工智能带来的科技产品，将会是人类智慧的容器。人工智能可以对人的意识、思维的信息过程进行模拟。人工智能不是人的智能，但能像人那样思考、也可能超过人的智能。人工智能是一门极富挑战性的科学，从事这项工作的人必须懂得计算机知识、心理学和哲学。人工智能是包括十分广泛的科学，它由不同的领域组成，如机器学习、计算机视觉等。总的说来，人工智能研究的一个主要目标是使机器能够胜任一些通常需要人类智能才能完成的复杂工作。但不同的时代、不同的人对这种复杂工作的理解是不同的。2017年12月，人工智能入选2017年度中国媒体十大流行语。2023年12月，英国首相里希·苏纳克表示，英国将在2024年建立全球首个人工智能安全研究所。"""

data = {
    "text": text,
    "max_sentences": 4
}

print("=" * 60)
print("测试 POST /api/summarize")
print("=" * 60)

response = requests.post(
    "http://localhost:8000/api/summarize",
    headers={"Content-Type": "application/json"},
    data=json.dumps(data, ensure_ascii=False).encode("utf-8")
)

print(f"状态码: {response.status_code}")
if response.status_code == 200:
    result = response.json()
    print("\n响应结果:")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    
    print(f"\n摘要文本 ({result['sentence_count']} 句):")
    print(result['summary_text'])
else:
    print(f"错误: {response.text}")

print("\n" + "=" * 60)
print("测试 GET /api/summaries")
print("=" * 60)

response = requests.get("http://localhost:8000/api/summaries?page=1&page_size=10")
print(f"状态码: {response.status_code}")
if response.status_code == 200:
    result = response.json()
    print(f"\n总记录数: {result['total']}")
    print(f"当前页: {result['page']}, 每页数量: {result['page_size']}")
    for item in result['items']:
        print(f"\n  ID: {item['id']}")
        print(f"  摘要预览: {item['summary_preview']}")
        print(f"  算法: {item['algorithm']}")
else:
    print(f"错误: {response.text}")
