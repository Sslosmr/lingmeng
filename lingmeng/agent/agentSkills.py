"""受信内置方法目录；模型只能读取显式登记的文本。"""

import hashlib

from lingmeng.apiErrors import ApiError
from lingmeng.config import projectRoot


builtinSkills = {
    "canvas": {
        "description": "数据库画布的节点组织、正文读写、连线引用、素材绑定与项目资料检索指南。",
        "documents": {"main": "canvas.md", "generation": "generation.md"},
    },
    "workflow": {
        "description": "多阶段创作工作流指南：按交付目标拆解步骤、衔接上下游素材并跟踪真实产出。",
        "documents": {"main": "workflow.md"},
    },
}


def skillCatalog() -> list[dict]:
    catalog = []
    for name, skill in builtinSkills.items():
        catalog.append({"name": name, "description": skill["description"], "sections": list(skill["documents"])})
    return catalog


def readSkill(name: str, section: str = "main") -> dict:
    skill = builtinSkills.get(name)
    if skill is None or section not in skill["documents"]:
        raise ValueError("内置 Skill 或资料不存在，请使用目录中的名称与 section")
    path = projectRoot / "skills" / skill["documents"][section]
    content = path.read_text(encoding="utf-8")
    version = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return {"name": name, "section": section, "version": version, "content": content}


def readSelectedSkill(prompt: str) -> dict | None:
    parts = prompt.split(maxsplit=1)
    if not parts or not parts[0].startswith("/skill:"):
        return None
    name = parts[0].removeprefix("/skill:")
    if name not in builtinSkills:
        raise ApiError(422, "unknownSkill", "技能不存在，请从「选择技能」菜单重新选择")
    return readSkill(name)
