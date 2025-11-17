import os

# 设置你的HF token
HF_TOKEN = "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"

# 设置下载路径
local_dir = "/root/autodl-tmp/.autodl/deployQwenMathPRM/model"
# 创建目录
os.makedirs(local_dir, exist_ok=True)

# 设置环境变量使用国内镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
print("开始下载 Qwen2.5-Math-PRM-7B 模型...")
from huggingface_hub import snapshot_download

try:
    # 使用国内镜像和你的token
    snapshot_download(
        repo_id="Qwen/Qwen2.5-Math-PRM-7B",
        local_dir=local_dir,
        local_dir_use_symlinks=False,
        resume_download=True,
        token=HF_TOKEN,
        max_workers=1,  # 减少线程数可能更稳定
    )
    print("✅ 下载成功！")

except Exception as e:
    print(f"❌ 镜像下载失败: {e}")

    # 尝试禁用hf_transfer
    print("尝试禁用hf_transfer下载...")
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

    try:
        snapshot_download(
            repo_id="Qwen/Qwen2.5-Math-PRM-7B",
            local_dir=local_dir,
            local_dir_use_symlinks=False,
            resume_download=True,
            token=HF_TOKEN,
        )
        print("✅ 禁用hf_transfer后下载成功！")
    except Exception as e2:
        print(f"❌ 所有下载尝试都失败: {e2}")
