from app.summarizers import ExtractiveSummarizer


def test_bug1_english_not_empty():
    """Bug 1: 全英文文章不再返回空摘要
    """
    print("=" * 60)
    print("Bug 1 测试: 全英文/数字文章不返回空摘要")
    print("=" * 60)
    
    summarizer = ExtractiveSummarizer()
    
    text = """Artificial Intelligence is transforming our world. 
    Machine learning powers many modern applications. 
    Deep learning achieves breakthrough results. 
    Researchers publish important findings regularly. 
    The field advances rapidly each year."""
    
    result = summarizer.summarize(text, 3)
    
    print(f"原文: {text[:100]}...")
    print(f"摘要: {result}")
    print(f"摘要长度: {len(result)} 字符")
    
    assert len(result.strip()) > 0, "返回了空摘要！Bug 1 未修复"
    print("✅ Bug 1 修复: 英文文章不再返回空摘要")


def test_bug2_sentence_count_limit():
    """Bug 2: 摘要句子数不超过限制
    """
    print("\n" + "=" * 60)
    print("Bug 2 测试: 摘要句子数不超过限制")
    print("=" * 60)
    
    summarizer = ExtractiveSummarizer()
    
    text = """
    人工智能是计算机科学的一个分支。
    它企图了解智能的实质。
    并生产出智能机器。
    该领域研究包括机器人技术。
    还包括语言识别技术。
    以及图像识别领域。
    自然语言处理也很重要。
    专家系统是应用之一。
    理论技术日益成熟。
    应用领域不断扩大。
    """
    
    all_ok = True
    for max_sent in range(3, 6):
        result = summarizer.summarize(text, max_sent)
        sentences = summarizer.split_sentences(result)
        actual_count = len(sentences)
        
        print(f"限制 {max_sent} 句，实际返回 {actual_count} 句")
        
        if actual_count > max_sent:
            print(f"❌ 失败: 句子数超过限制")
            all_ok = False
    
    assert all_ok, "Bug 2 未修复"
    print("✅ Bug 2 修复: 句子数不超过限制")


def test_bug3_markdown_cleanup():
    """Bug 3: Markdown标记被清洗
    """
    print("\n" + "=" * 60)
    print("Bug 3 测试: Markdown标记清洗")
    print("=" * 60)
    
    summarizer = ExtractiveSummarizer()
    
    md_text = """# 人工智能简介

**人工智能**是重要技术。

## 应用领域

- *机器人*发展很快
- **自然语言处理**很重要
- `机器学习`是核心

### 链接

查看[官网](https://example.com)。

![图片](https://example.com/img.png)

人工智能改变世界。这项技术影响深远。我们需要关注伦理。"""
    
    result = summarizer.summarize(md_text, 3)
    
    print(f"清洗后的摘要: {result[:200]}...")
    
    has_md = False
    issues = []
    
    if "#" in result and "人工智能简介" not in result:
        has_md = True
        issues.append("标题标记 #")
    
    if "**" in result:
        has_md = True
        issues.append("粗体标记 **")
    
    if "`" in result:
        has_md = True
        issues.append("代码标记 `")
    
    if "[" in result and "](" in result:
        has_md = True
        issues.append("链接标记 []()")
    
    if "https://example.com/img.png" in result:
        has_md = True
        issues.append("图片URL")
    
    if has_md:
        print(f"❌ 失败: 发现未清洗的标记: {issues}")
    else:
        print("✅ Bug 3 修复: Markdown标记已清洗")
    
    assert not has_md, f"Bug 3 未修复: {issues}"


def test_bug4_database_length_limit():
    """Bug 4: 长度限制验证
    """
    print("\n" + "=" * 60)
    print("Bug 4 测试: 长度限制验证")
    print("=" * 60)
    
    from app.schemas.summary import SummaryCreate
    from pydantic import ValidationError
    
    text_2000 = "测试" * 1000
    assert len(text_2000) == 2000
    
    try:
        req = SummaryCreate(text=text_2000, max_sentences=4)
        print(f"2000字文本: 通过验证")
    except ValidationError as e:
        print(f"❌ 2000字验证失败: {e}")
        assert False
    
    text_2001 = "测试" * 1000 + "字"
    assert len(text_2001) == 2001
    
    try:
        req = SummaryCreate(text=text_2001, max_sentences=4)
        print(f"❌ 2001字文本: 应该被拒绝但通过了")
        assert False, "Pydantic没有限制长度"
    except ValidationError:
        print(f"2001字文本: 正确被拒绝")
    
    print("✅ Bug 4 修复: Pydantic Schema限制2000字")


def test_mixed_language():
    """额外测试: 中英混合文章"""
    print("\n" + "=" * 60)
    print("额外测试: 中英混合文章")
    print("=" * 60)
    
    summarizer = ExtractiveSummarizer()
    
    text = """人工智能（Artificial Intelligence）是热门技术。
    Machine Learning是核心领域。
    中国在AI研究投入很大。
    Deep Learning发展迅速。
    我们需要关注伦理问题。"""
    
    result = summarizer.summarize(text, 3)
    sentences = summarizer.split_sentences(result)
    
    print(f"摘要句子数: {len(sentences)}")
    print(f"摘要: {result}")
    
    assert len(result.strip()) > 0, "中英混合返回空摘要"
    print("✅ 中英混合文章测试通过")


if __name__ == "__main__":
    print("开始测试4个Bug修复...\n")
    
    test_bug1_english_not_empty()
    test_bug2_sentence_count_limit()
    test_bug3_markdown_cleanup()
    test_bug4_database_length_limit()
    test_mixed_language()
    
    print("\n" + "=" * 60)
    print("🎉 所有4个Bug修复验证通过！")
    print("=" * 60)
