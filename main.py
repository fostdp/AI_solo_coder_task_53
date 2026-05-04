from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.database import init_db
from app.routers import summary_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="文本摘要生成 API",
    description="一个使用 FastAPI 开发的文本摘要生成服务，支持中文文章摘要提取。\n"
                "当前使用抽取式算法（简化 TextRank），架构支持未来替换为生成式模型。",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(summary_router)


@app.get("/", summary="健康检查")
def root():
    return {
        "message": "文本摘要生成 API 服务运行中",
        "version": "1.0.0",
        "docs": "/docs",
        "openapi": "/openapi.json"
    }


@app.get("/health", summary="健康检查端点")
def health_check():
    return {"status": "healthy"}
