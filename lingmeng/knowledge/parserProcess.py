"""控制文档解析进程的内存、时限与取消，子进程不接触数据库和应用凭据。"""

import json
import os
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path
from threading import Event

from lingmeng.apiErrors import ApiError
from lingmeng.config import projectRoot
from lingmeng.knowledge.documentParser import parserMemoryLimit, parserOutputLimit, parserTimeout


def constrainWindowsProcess(process: subprocess.Popen):
    import win32api
    import win32con
    import win32job

    job = None
    try:
        job = win32job.CreateJobObject(None, "")
        infoClass = win32job.JobObjectExtendedLimitInformation
        info = win32job.QueryInformationJobObject(job, infoClass)
        info["BasicLimitInformation"]["LimitFlags"] = (
            win32job.JOB_OBJECT_LIMIT_PROCESS_MEMORY | win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        info["ProcessMemoryLimit"] = parserMemoryLimit
        win32job.SetInformationJobObject(job, infoClass, info)
        handle = win32api.OpenProcess(win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE, False, process.pid)
        try:
            win32job.AssignProcessToJobObject(job, handle)
        finally:
            handle.Close()
        return job
    except Exception:
        if job is not None:
            job.Close()
        raise ApiError(503, "knowledgeParseIsolation", "无法设置文档解析的 Windows 内存限制") from None


def runParser(source: Path, fileFormat: str, digest: str, output: Path, stopped: Event) -> None:
    if stopped.is_set():
        raise InterruptedError("资料解析已停止")
    environment = {key: value for key, value in os.environ.items()
                   if key.upper() in {"SYSTEMROOT", "WINDIR", "LANG", "LC_ALL", "TEMP", "TMP", "TMPDIR"}}
    executable = sys.executable
    if sys.platform == "win32":
        # Windows 虚拟环境重定向器会创建第二个进程。直接启动解释器，PID 对应真正的解析进程。
        executable = sys._base_executable
        environment["PYTHONPATH"] = sysconfig.get_path("platlib")
    arguments = [executable, "-s", "-m", "lingmeng.knowledge.documentParser", str(source), fileFormat, digest, str(output)]
    with subprocess.Popen(arguments, cwd=projectRoot, env=environment,
                          stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
        job = None
        try:
            if sys.platform == "win32":
                job = constrainWindowsProcess(process)
            process.stdin.write(b"1")
            process.stdin.close()
            deadline = time.monotonic() + parserTimeout
            while True:
                if stopped.wait(0.1):
                    raise InterruptedError("资料解析已停止")
                status = process.poll()
                if status == 0:
                    return
                if time.monotonic() >= deadline:
                    raise ApiError(408, "knowledgeParseTimeout", "文档解析超过 60 秒")
                if status is not None:
                    raise ApiError(422, "knowledgeParseFailed", "文档解析进程异常退出，请核对原件")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            if job is not None:
                job.Close()


def parseDocument(source: Path, fileFormat: str, digest: str, stopped: Event) -> dict:
    with tempfile.TemporaryDirectory(prefix="toonflowKnowledge") as directory:
        output = Path(directory) / "extracted.json"
        runParser(source, fileFormat, digest, output, stopped)
        try:
            with output.open("rb") as file:
                raw = file.read(parserOutputLimit + 1)
            if len(raw) > parserOutputLimit:
                raise ValueError("解析结果过大")
            result = json.loads(raw)
        except (OSError, ValueError):
            raise ApiError(422, "knowledgeParseFailed", "无法读取文档解析结果") from None
    if "errorCode" in result:
        raise ApiError(422, result["errorCode"], result["message"])
    return result
