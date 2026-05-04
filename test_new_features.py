import json
from app.summarizers import FallbackSummarizer, ExtractiveSummarizer, HFApiSummarizer
from app.utils.rouge import RougeScorer, calculate_rouge


def test_fallback_summarizer():
    print("=" * 60)
    print("测试1: Fallback 摘要器机制")
    print("=" * 60)
    
    summarizer = FallbackSummarizer(
        primary_summarizer=None,
        fallback_summarizer=ExtractiveSummarizer()
    )
    
    text = """人工智能是计算机科学的一个重要分支。
    它研究如何使计算机能够模拟人类的智能行为。
    机器学习是人工智能的核心技术之一。
    深度学习在近年来取得了重大突破。
    自然语言处理让机器能够理解人类语言。
    计算机视觉使机器能够识别图像和视频。
    人工智能正在深刻改变我们的生活方式。"""
    
    result = summarizer.summarize(text, 3)
    
    print(f"Primary 可用: {summarizer.is_primary_available()}")
    print(f"使用了 Fallback: {summarizer.used_fallback}")
    print(f"算法名称: {summarizer.algorithm_name}")
    print(f"摘要结果: {result[:150]}...")
    
    assert len(result) > 0, "返回空摘要"
    print("✅ Fallback 机制测试通过")


def test_rouge_scorer():
    print("\n" + "=" * 60)
    print("测试2: ROUGE 评估模块")
    print("=" * 60)
    
    scorer = RougeScorer(language="chinese")
    
    reference = "人工智能是计算机科学的重要分支，研究如何使计算机模拟人类智能行为。"
    candidate_1 = "人工智能是计算机科学的重要分支，研究如何使计算机模拟人类智能。"
    candidate_2 = "今天天气很好，适合出去散步。"
    
    print(f"参考摘要: {reference}")
    print(f"\n候选摘要1 (相似): {candidate_1}")
    scores_1 = scorer.score(candidate_1, reference)
    print(f"  ROUGE-1: {scores_1['rouge-1']}")
    print(f"  ROUGE-L: {scores_1['rouge-l']}")
    
    print(f"\n候选摘要2 (不相关): {candidate_2}")
    scores_2 = scorer.score(candidate_2, reference)
    print(f"  ROUGE-1: {scores_2['rouge-1']}")
    print(f"  ROUGE-L: {scores_2['rouge-l']}")
    
    assert scores_1['rouge-1']['f1'] > scores_2['rouge-1']['f1'], "相似摘要分数应该更高"
    print("✅ ROUGE 评估模块测试通过")


def test_rouge_english():
    print("\n" + "=" * 60)
    print("测试3: ROUGE 英文评估")
    print("=" * 60)
    
    scorer = RougeScorer(language="english")
    
    reference = "Artificial intelligence is an important branch of computer science that studies how to simulate human intelligence."
    candidate = "AI is an important field of computer science that focuses on simulating human intelligence."
    
    print(f"参考摘要: {reference}")
    print(f"候选摘要: {candidate}")
    
    scores = scorer.score(candidate, reference)
    print(f"\nROUGE-1: {scores['rouge-1']}")
    print(f"ROUGE-L: {scores['rouge-l']}")
    
    assert scores['rouge-1']['f1'] > 0, "英文评估应该有分数"
    print("✅ ROUGE 英文评估测试通过")


def test_force_extractive():
    print("\n" + "=" * 60)
    print("测试4: 强制使用抽取式摘要")
    print("=" * 60)
    
    from app.schemas.summary import SummaryCreate
    from app.services.summary_service import SummaryService
    from app.database import SessionLocal, init_db, Base, engine
    
    Base.metadata.drop_all(bind=engine)
    init_db()
    
    db = SessionLocal()
    try:
        service = SummaryService(db)
        
        text = """人工智能是计算机科学的一个重要分支。
        它研究如何使计算机能够模拟人类的智能行为。
        机器学习是人工智能的核心技术之一。
        深度学习在近年来取得了重大突破。
        自然语言处理让机器能够理解人类语言。"""
        
        request_normal = SummaryCreate(text=text, max_sentences=3, force_extractive=False)
        request_force = SummaryCreate(text=text, max_sentences=3, force_extractive=True)
        
        result_normal = service.create_summary(request_normal)
        result_force = service.create_summary(request_force)
        
        print(f"普通模式算法: {result_normal.algorithm}")
        print(f"强制抽取式算法: {result_force.algorithm}")
        print(f"强制抽取式摘要: {result_force.summary_text}")
        
        assert result_force.algorithm == "extractive", "强制模式应该使用抽取式"
        print("✅ 强制抽取式测试通过")
    finally:
        db.close()


def test_database_model():
    print("\n" + "=" * 60)
    print("测试5: 数据库模型扩展")
    print("=" * 60)
    
    from app.models.summary import Summary
    from datetime import datetime
    
    summary = Summary(
        original_text="测试原文",
        summary_text="测试摘要",
        sentence_count=2,
        algorithm="extractive"
    )
    
    summary.set_feedback(1)
    print(f"设置反馈为 1 (点赞): feedback={summary.feedback}, feedback_at={summary.feedback_at}")
    
    summary.set_feedback(-1)
    print(f"设置反馈为 -1 (点踩): feedback={summary.feedback}")
    
    rouge_scores = {
        "rouge-1": {"precision": 0.8, "recall": 0.75, "f1": 0.77},
        "rouge-l": {"precision": 0.7, "recall": 0.65, "f1": 0.67}
    }
    summary.set_rouge_scores(rouge_scores)
    print(f"设置 ROUGE 分数: {summary.get_rouge_scores()}")
    
    assert summary.feedback == -1
    assert summary.rouge_scores is not None
    print("✅ 数据库模型扩展测试通过")


if __name__ == "__main__":
    print("开始测试新功能...\n")
    
    test_fallback_summarizer()
    test_rouge_scorer()
    test_rouge_english()
    test_force_extractive()
    test_database_model()
    
    print("\n" + "=" * 60)
    print("🎉 所有新功能测试通过！")
    print("=" * 60)
