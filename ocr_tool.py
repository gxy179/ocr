# -*- coding: utf-8 -*-
"""
单据OCR信息提取工具
基于百度PaddleOCR，支持自动识别各类单据中的关键信息
"""

import os
import re
import sys
import io
import json
import glob
from datetime import datetime
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from paddleocr import PaddleOCR


IMAGES_DIR = Path(__file__).parent / "images"
RESULTS_DIR = Path(__file__).parent / "results"


def init_ocr():
    """初始化PaddleOCR引擎"""
    ocr = PaddleOCR(lang="ch")
    return ocr


def extract_text(ocr, image_path: str) -> list[dict]:
    """
    对图片执行OCR，返回识别结果列表。
    每个元素包含 text（文字）、confidence（置信度）、position（坐标）。
    """
    extracted = []
    for result in ocr.predict(image_path):
        res = result.json.get("res", result.json)
        texts = res.get("rec_texts", [])
        scores = res.get("rec_scores", [])
        polys = res.get("rec_polys", [])
        for i, text in enumerate(texts):
            extracted.append({
                "text": text.strip(),
                "confidence": round(scores[i], 4) if i < len(scores) else 0,
                "position": polys[i] if i < len(polys) else [],
            })

    return extracted


# ──────────────── 关键信息提取规则 ────────────────

DATE_PATTERNS = [
    r"(\d{4})[年/\-.](\d{1,2})[月/\-.](\d{1,2})[日号]?",
    r"(\d{4})(\d{2})(\d{2})",
]

MONEY_PATTERNS = [
    r"[¥￥]\s*([\d,]+\.?\d*)",
    r"([\d,]+\.?\d*)\s*元",
    r"合\s*计[：:]*\s*[¥￥]?\s*([\d,]+\.?\d*)",
    r"金\s*额[：:]*\s*[¥￥]?\s*([\d,]+\.?\d*)",
    r"总\s*[计价][：:]*\s*[¥￥]?\s*([\d,]+\.?\d*)",
    r"小\s*计[：:]*\s*[¥￥]?\s*([\d,]+\.?\d*)",
    r"实付[：:]*\s*[¥￥]?\s*([\d,]+\.?\d*)",
]

INVOICE_NO_PATTERNS = [
    r"发票号[码]?[：:]\s*(\d+)",
    r"票据号[码]?[：:]\s*(\d+)",
    r"单据号[：:]\s*(\w+)",
    r"编号[：:]\s*(\w+)",
    r"No[.：:]\s*(\w+)",
    r"NO[.：:]\s*(\w+)",
    r"发票代码[：:]\s*(\d+)",
]

INVOICE_CODE_PATTERNS = [
    r"发票代码[：:]\s*(\d+)",
    r"机器编号[：:]\s*(\d+)",
]

TAX_PATTERNS = [
    r"税[额率][：:]*\s*[¥￥]?\s*([\d,]+\.?\d*)",
    r"税\s*[额率][：:]*\s*([\d,.]+%?)",
]


def find_dates(texts: list[str]) -> list[str]:
    dates = []
    for text in texts:
        for pat in DATE_PATTERNS:
            for m in re.finditer(pat, text):
                groups = m.groups()
                try:
                    y, mo, d = int(groups[0]), int(groups[1]), int(groups[2])
                    if 1900 < y < 2100 and 1 <= mo <= 12 and 1 <= d <= 31:
                        dates.append(f"{y}-{mo:02d}-{d:02d}")
                except (ValueError, IndexError):
                    pass
    return list(dict.fromkeys(dates))


def find_amounts(texts: list[str]) -> list[str]:
    amounts = []
    for text in texts:
        for pat in MONEY_PATTERNS:
            for m in re.finditer(pat, text):
                val = m.group(1).replace(",", "")
                if val and float(val) > 0:
                    amounts.append(val)
    return list(dict.fromkeys(amounts))


def find_invoice_numbers(texts: list[str]) -> list[str]:
    numbers = []
    for text in texts:
        for pat in INVOICE_NO_PATTERNS:
            for m in re.finditer(pat, text):
                numbers.append(m.group(1))
    return list(dict.fromkeys(numbers))


def find_invoice_codes(texts: list[str]) -> list[str]:
    codes = []
    for text in texts:
        for pat in INVOICE_CODE_PATTERNS:
            for m in re.finditer(pat, text):
                codes.append(m.group(1))
    return list(dict.fromkeys(codes))


def find_tax_info(texts: list[str]) -> list[str]:
    taxes = []
    for text in texts:
        for pat in TAX_PATTERNS:
            for m in re.finditer(pat, text):
                taxes.append(m.group(1).replace(",", ""))
    return list(dict.fromkeys(taxes))


def guess_document_type(texts: list[str]) -> str:
    full_text = " ".join(texts)
    type_keywords = {
        "增值税发票": ["增值税", "专用发票", "普通发票"],
        "收据": ["收据", "收款"],
        "报销单": ["报销", "费用报销"],
        "出库单": ["出库", "出库单"],
        "入库单": ["入库", "入库单"],
        "送货单": ["送货", "送货单"],
        "采购单": ["采购", "采购单", "采购订单"],
        "销售单": ["销售", "销售单"],
        "合同": ["合同", "协议书", "甲方", "乙方"],
        "银行回单": ["银行", "回单", "转账"],
        "机票行程单": ["航空", "机票", "行程单", "航班"],
        "火车票": ["火车", "铁路", "车次"],
        "出租车发票": ["出租", "打车", "里程"],
        "定额发票": ["定额发票"],
        "电子发票": ["电子发票"],
    }
    for doc_type, keywords in type_keywords.items():
        if any(kw in full_text for kw in keywords):
            return doc_type
    return "未知单据类型"


def find_buyer_seller(texts: list[str]) -> dict:
    info = {}
    full_text = "\n".join(texts)
    buyer_patterns = [
        r"购[买方货][方名][称]?[：:]\s*(.+)",
        r"购\s*方[：:]\s*(.+)",
        r"客户[名称]*[：:]\s*(.+)",
        r"买[方受][：:]\s*(.+)",
    ]
    seller_patterns = [
        r"销[售方货][方名][称]?[：:]\s*(.+)",
        r"销\s*方[：:]\s*(.+)",
        r"供[应货]商[名称]*[：:]\s*(.+)",
        r"卖方[：:]\s*(.+)",
    ]
    for pat in buyer_patterns:
        m = re.search(pat, full_text)
        if m:
            info["购买方"] = m.group(1).strip()
            break
    for pat in seller_patterns:
        m = re.search(pat, full_text)
        if m:
            info["销售方"] = m.group(1).strip()
            break
    return info


def extract_key_info(ocr_results: list[dict]) -> dict:
    """从OCR结果中提取关键信息"""
    texts = [r["text"] for r in ocr_results]
    full_text = " ".join(texts)

    key_info = {
        "单据类型": guess_document_type(texts),
        "全部文本": texts,
    }

    dates = find_dates(texts)
    if dates:
        key_info["日期"] = dates

    amounts = find_amounts(texts)
    if amounts:
        key_info["金额"] = amounts

    invoice_nos = find_invoice_numbers(texts)
    if invoice_nos:
        key_info["发票/单据号"] = invoice_nos

    invoice_codes = find_invoice_codes(texts)
    if invoice_codes:
        key_info["发票代码"] = invoice_codes

    taxes = find_tax_info(texts)
    if taxes:
        key_info["税额/税率"] = taxes

    buyer_seller = find_buyer_seller(texts)
    if buyer_seller:
        key_info.update(buyer_seller)

    # 提取所有 "键：值" 形式的字段
    kv_pairs = {}
    for text in texts:
        m = re.match(r"^(.{2,10})[：:]\s*(.+)$", text)
        if m:
            k, v = m.group(1).strip(), m.group(2).strip()
            if k and v and k not in kv_pairs:
                kv_pairs[k] = v
    if kv_pairs:
        key_info["识别到的键值对"] = kv_pairs

    return key_info


# ──────────────── 输出与主流程 ────────────────

def print_divider(char="─", length=60):
    print(char * length)


def print_result(image_path: str, key_info: dict):
    """格式化打印提取结果"""
    print()
    print_divider("═")
    print(f"  [文件] {Path(image_path).name}")
    print(f"  [路径] {image_path}")
    print_divider("═")

    doc_type = key_info.get("单据类型", "未知")
    print(f"  [类型] {doc_type}")
    print_divider()

    for field in ["日期", "金额", "发票/单据号", "发票代码", "税额/税率", "购买方", "销售方"]:
        if field in key_info:
            val = key_info[field]
            if isinstance(val, list):
                val = " | ".join(val)
            print(f"  ▸ {field}: {val}")

    kv = key_info.get("识别到的键值对", {})
    if kv:
        print_divider("·")
        print("  [键值对]")
        for k, v in kv.items():
            print(f"     {k}: {v}")

    print_divider("·")
    print("  [全部识别文本]")
    for i, t in enumerate(key_info.get("全部文本", []), 1):
        print(f"     [{i:02d}] {t}")

    print_divider("═")
    print()


def save_result(image_path: str, key_info: dict, ocr_results: list[dict]):
    """将结果保存为JSON文件"""
    RESULTS_DIR.mkdir(exist_ok=True)
    stem = Path(image_path).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = RESULTS_DIR / f"{stem}_{timestamp}.json"

    output = {
        "源文件": str(image_path),
        "提取时间": datetime.now().isoformat(),
        "关键信息": {k: v for k, v in key_info.items() if k != "全部文本"},
        "全部文本": key_info.get("全部文本", []),
        "OCR详细结果": [
            {"text": r["text"], "confidence": r["confidence"]}
            for r in ocr_results
        ],
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"  [已保存] {output_path}")
    return output_path


def get_image_files(path: str = None) -> list[str]:
    """获取要处理的图片文件列表"""
    supported_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp", ".pdf"}

    if path and os.path.isfile(path):
        return [path]

    search_dir = path if path and os.path.isdir(path) else str(IMAGES_DIR)

    files = []
    for ext in supported_ext:
        files.extend(glob.glob(os.path.join(search_dir, f"*{ext}")))
        files.extend(glob.glob(os.path.join(search_dir, f"*{ext.upper()}")))

    return sorted(set(files))


def process_images(image_path: str = None):
    """主处理流程"""
    print("\n[*] 正在初始化 PaddleOCR 引擎...")
    ocr = init_ocr()
    print("[OK] 初始化完成\n")

    images = get_image_files(image_path)

    if not images:
        target = image_path or str(IMAGES_DIR)
        print(f"[!] 未找到图片文件！")
        print(f"    请将单据图片放入: {target}")
        print(f"    支持格式: jpg, jpeg, png, bmp, tiff, webp, pdf")
        return

    print(f"[*] 找到 {len(images)} 个图片文件，开始处理...\n")

    all_results = []
    for i, img in enumerate(images, 1):
        print(f"[{i}/{len(images)}] 正在识别: {Path(img).name}")
        try:
            ocr_results = extract_text(ocr, img)
            if not ocr_results:
                print(f"  [!] 未识别到文字内容，跳过\n")
                continue

            key_info = extract_key_info(ocr_results)
            print_result(img, key_info)
            saved_path = save_result(img, key_info, ocr_results)
            all_results.append({
                "image": img,
                "key_info": key_info,
                "saved_to": str(saved_path),
            })
        except Exception as e:
            print(f"  [X] 处理失败: {e}\n")

    print_divider("═")
    print(f"[OK] 处理完成！共处理 {len(all_results)}/{len(images)} 个文件")
    print(f"[*] 结果保存在: {RESULTS_DIR}")
    print_divider("═")

    return all_results


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else None
    process_images(target)
