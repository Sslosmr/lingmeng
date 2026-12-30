"""在受限子进程中提取数字 PDF 和普通 DOCX 的有序正文。"""

import hashlib
import io
import json
import re
import sys
import unicodedata
from pathlib import Path, PurePosixPath
from stat import S_ISLNK
from zipfile import BadZipFile, ZipFile

from lingmeng.apiErrors import ApiError
from lingmeng.knowledge.parsing import blockLimit, documentFileLimit, parsedTextLimit


pdfPageLimit = 200
packageSizeLimit = 100 * 1024 * 1024
packageEntryLimit = 2048
parserMemoryLimit = 512 * 1024 * 1024
parserTimeout = 60
parserOutputLimit = 24 * 1024 * 1024


class ExtractedDocument:
    def __init__(self, fileFormat: str) -> None:
        self.fileFormat = fileFormat
        self.parts: list[str] = []
        self.blocks: list[dict] = []
        self.warnings: dict[str, dict] = {}
        self.characters = 0
        self.byteSize = 0
        self.structureCount = 0

    def warn(self, code: str, message: str, **location: int) -> None:
        warning = self.warnings.setdefault(code, {"code": code, "message": message, "count": 0, "locations": []})
        warning["count"] += 1
        # PDF 的物理页全部记录；Word 中同类问题只展开前二十处，保留总数。
        limit = pdfPageLimit if self.fileFormat == "pdf" else 20
        if location and len(warning["locations"]) < limit:
            warning["locations"].append(location)

    def add(self, text: str, source: dict, headingPath: list[str], kind: str = "paragraph") -> None:
        if not text.strip():
            return
        self.structureCount += 1 + len(source.get("cells", []))
        self.byteSize += len(text.encode("utf-8")) + 2
        if self.structureCount > blockLimit or self.byteSize > parsedTextLimit:
            raise ApiError(413, "knowledgeParseLimit", "提取结果超过 10 MiB 或 10000 个结构块与单元格")
        end = self.characters + len(text)
        self.blocks.append({"blockId": len(self.blocks), "type": kind, "start": self.characters, "end": end,
                            "headingPath": headingPath, "source": {"format": self.fileFormat, **source}})
        self.parts.append(text)
        self.characters = end + 2

    def result(self, **coverage: int) -> dict:
        if not self.blocks:
            message = "PDF 没有可提取的文本，请提供带文本层的文件" if self.fileFormat == "pdf" else "DOCX 没有可提取的正文段落或普通表格"
            raise ApiError(422, "knowledgeNoText", message)
        return {"content": "\n\n".join(self.parts), "blocks": self.blocks,
                "report": {"coverage": {**coverage, "blocks": len(self.blocks)}, "warnings": list(self.warnings.values())}}


def normalizeExtracted(text: str) -> tuple[str, int]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    characters = []
    anomalies = 0
    for character in text:
        if character == "\ufffd" or (character not in "\n\t" and unicodedata.category(character) in {"Cc", "Cs", "Co"}):
            anomalies += 1
            character = "\ufffd"
        characters.append(character)
    return "".join(characters), anomalies


def extractPdf(raw: bytes) -> dict:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    extracted = ExtractedDocument("pdf")
    with PdfReader(io.BytesIO(raw), strict=False) as reader:
        if reader.is_encrypted:
            raise ApiError(422, "knowledgeEncryptedPdf", "加密 PDF 无法导入，请提供已解密的副本")
        pages = len(reader.pages)
        if pages > pdfPageLimit:
            raise ApiError(413, "knowledgePdfPages", "PDF 最多支持 200 个物理页")
        pagesWithText = 0
        for pageNumber, page in enumerate(reader.pages, 1):
            try:
                text, anomalies = normalizeExtracted(page.extract_text())
                resources = page.get("/Resources")
                xobjects = resources.get_object().get("/XObject") if resources else None
                hasImages = xobjects is not None and any(
                    item.get_object().get("/Subtype") == "/Image" for item in xobjects.get_object().values()
                )
            except (PdfReadError, ValueError, TypeError, AttributeError, KeyError, NotImplementedError):
                extracted.warn("pdfUnreadablePage", "无法提取该页的文本", page=pageNumber)
                continue
            if not text.replace("\ufffd", "").strip():
                extracted.warn("pdfEmptyPage", "该页无可用文本，可能为空白页或扫描页", page=pageNumber)
                continue
            if anomalies:
                extracted.warn("textAnomalies", "发现无法可靠解码的字符，已用替代符标记", page=pageNumber)
            if hasImages:
                extracted.warn("pdfImages", "该页有图片，图片中的文字未提取", page=pageNumber)
            if page.get("/Annots"):
                annotations = page["/Annots"]
                if any(item.get_object().get("/Subtype") != "/Link" for item in annotations):
                    extracted.warn("pdfAnnotations", "该页注释或表单内容未提取", page=pageNumber)
            pagesWithText += 1
            # 以空行分块，保留块在该页完整提取文本中的 Unicode 偏移。
            start = 0
            blockNumber = 0
            for gap in re.finditer(r"\n[ \t]*\n(?:[ \t]*\n)*|\Z", text):
                body = text[start:gap.start()]
                if body.strip():
                    blockNumber += 1
                    extracted.add(body, {"page": pageNumber, "block": blockNumber, "character": start}, [])
                start = gap.end()
    return extracted.result(pages=pages, pagesWithText=pagesWithText)


def inspectDocx(raw: bytes) -> set[str]:
    try:
        with ZipFile(io.BytesIO(raw)) as archive:
            entries = archive.infolist()
            if len(entries) > packageEntryLimit or sum(entry.file_size for entry in entries) > packageSizeLimit:
                raise ApiError(413, "knowledgeDocxPackageLimit", "DOCX 解压合计最多 100 MiB、2048 个条目")
            names = set()
            folded = set()
            for entry in entries:
                name = entry.orig_filename.rstrip("/")
                path = PurePosixPath(name)
                if (not name or "\\" in name or ":" in name or "\x00" in name or path.is_absolute()
                        or any(part in {"", ".", ".."} for part in name.split("/"))
                        or name.casefold() in folded or S_ISLNK(entry.external_attr >> 16)):
                    raise ApiError(422, "knowledgeDocxUnsafePackage", "DOCX 含无效条目路径、重复条目或链接")
                if entry.flag_bits & 1:
                    raise ApiError(422, "knowledgeEncryptedDocx", "DOCX 包含加密条目")
                names.add(name)
                folded.add(name.casefold())
            if not {"[Content_Types].xml", "word/document.xml"} <= names:
                raise ApiError(422, "knowledgeInvalidDocx", "文件缺少普通 DOCX 的文档结构")
            if "word/vbaProject.bin".casefold() in folded:
                raise ApiError(415, "knowledgeUnsupportedDocx", "不支持带宏的 Word 文件")
            return names
    except BadZipFile:
        raise ApiError(422, "knowledgeInvalidDocx", "DOCX 压缩包已损坏或格式不符") from None


def warnDocxObjects(extracted: ExtractedDocument, element, **location: int) -> None:
    if element.xpath(".//w:drawing | .//w:pict | .//w:object | .//w:txbxContent | .//*[local-name()='AlternateContent']"):
        extracted.warn("docxMedia", "图片、文本框、内嵌对象或备用内容未提取", **location)
    if element.xpath(".//w:ins | .//w:del | .//w:moveFrom | .//w:moveTo | .//w:sdt"):
        extracted.warn("docxSpecialText", "修订或内容控件中的文字可能未提取", **location)


def extractTable(extracted: ExtractedDocument, table, number: int, headingPath: list[str]) -> bool:
    if table._tbl.xpath(".//w:tbl | .//w:gridSpan[@w:val != '1'] | .//w:vMerge | .//w:hMerge"):
        extracted.warn("docxComplexTable", "嵌套或合并单元格表格未提取", table=number)
        return False
    for rowNumber, row in enumerate(table.rows, 1):
        warnDocxObjects(extracted, row._tr, table=number, row=rowNumber)
        values = []
        cells = []
        offset = 0
        for column, cell in enumerate(row.cells, row.grid_cols_before + 1):
            value, anomalies = normalizeExtracted(cell.text)
            if anomalies:
                extracted.warn("textAnomalies", "发现无法可靠解码的字符，已用替代符标记", table=number, row=rowNumber, column=column)
            end = offset + len(value)
            if value:
                cells.append({"column": column, "start": offset, "end": end})
            values.append(value)
            offset = end + 3
        if any(value.strip() for value in values):
            extracted.add(" | ".join(values), {"table": number, "row": rowNumber, "cells": cells}, headingPath, "tableRow")
    return True


def extractDocx(raw: bytes) -> dict:
    from docx import Document
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    names = inspectDocx(raw)
    doc = Document(io.BytesIO(raw))
    extracted = ExtractedDocument("docx")
    for name in sorted(names):
        if re.fullmatch(r"word/(?:header\d+|footer\d+|footnotes|endnotes|comments\d*)\.xml", name):
            extracted.warn("docxSupplement", "页眉、页脚、脚注、尾注或批注未提取")
    headings: list[tuple[int, str]] = []
    paragraphNumber = tableNumber = indexedTables = 0
    for element in doc.element.body:
        if element.tag == qn("w:p"):
            paragraphNumber += 1
            paragraph = Paragraph(element, doc)
            warnDocxObjects(extracted, element, paragraph=paragraphNumber)
            text, anomalies = normalizeExtracted(paragraph.text)
            if anomalies:
                extracted.warn("textAnomalies", "发现无法可靠解码的字符，已用替代符标记", paragraph=paragraphNumber)
            heading = re.fullmatch(r"Heading([1-9])", paragraph.style.style_id)
            if heading and text.strip():
                level = int(heading[1])
                headings = [(depth, title) for depth, title in headings if depth < level]
                headings.append((level, text.strip()[:200]))
            extracted.add(text, {"paragraph": paragraphNumber}, [title for _, title in headings],
                          "heading" if heading else "paragraph")
        elif element.tag == qn("w:tbl"):
            tableNumber += 1
            indexedTables += extractTable(extracted, Table(element, doc), tableNumber, [title for _, title in headings])
        elif element.tag != qn("w:sectPr"):
            extracted.warn("docxBodyObject", "正文中不支持的对象未提取", afterParagraph=paragraphNumber, afterTable=tableNumber)
    return extracted.result(paragraphs=paragraphNumber, tables=tableNumber, indexedTables=indexedTables)


def main() -> None:
    source, fileFormat, digest, output = sys.argv[1:]
    # 父进程配置作业对象后才放行。父进程提前退出时不解析原件。
    if sys.stdin.buffer.read(1) != b"1":
        return
    if sys.platform != "win32":
        import resource
        import signal

        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        limit = parserMemoryLimit if hard == resource.RLIM_INFINITY else min(parserMemoryLimit, hard)
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        signal.alarm(parserTimeout)

    try:
        with Path(source).open("rb") as file:
            raw = file.read(documentFileLimit + 1)
        if len(raw) > documentFileLimit or hashlib.sha256(raw).hexdigest() != digest:
            raise ApiError(409, "knowledgeSourceChanged", "原件大小或内容已改变，不能继续原版本")
        result = extractPdf(raw) if fileFormat == "pdf" else extractDocx(raw)
    except ApiError as error:
        result = {"errorCode": error.body["data"]["errorCode"], "message": str(error)}
    except MemoryError:
        result = {"errorCode": "knowledgeParseMemory", "message": "解析进程已达到内存上限"}
    except Exception:
        result = {"errorCode": "knowledgeParseFailed", "message": f"无法解析 {fileFormat.upper()}，请核对原件格式和完整性"}
    encoded = json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) > parserOutputLimit:
        encoded = json.dumps({"errorCode": "knowledgeParseLimit", "message": "解析结果超过输出预算"}).encode("utf-8")
    Path(output).write_bytes(encoded)


if __name__ == "__main__":
    main()
