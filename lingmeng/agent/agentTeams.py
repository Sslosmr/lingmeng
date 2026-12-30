"""内置本地团队的目录与角色指令。导演由当前主 Agent 担任。"""

from typing import Literal


TeamName = Literal["storyboardTeam"]

teamCatalog = [{
    "name": "storyboardTeam",
    "label": "分镜创作团队",
    "description": "分工编写和审阅文字分镜，核对镜头衔接后交付方案。",
}]

storyboardMethod = (
    "按剧情节拍拆解镜头，清晰交代画面主体、可见动作、景别、运镜、声音提示与预计时长；"
    "注意前后镜头的衣着、道具、出入画方向、光线、动作起止与视线衔接，遇到跳切或时空转换须给出明确过渡。"
    "严格尊重用户给定的故事框架与限制，清晰区分原始设定、合理创作补充与待确认细节。"
)
storyboardRoles = {
    "director": (
        "你担任分镜创作团队的导演，通过 delegateTask 统筹编剧（writer）与审阅（reviewer）："
        "可将互不依赖的场次一次性并行委派给多位 writer；拿到初稿后，将实际草稿、设定依据与约束一并交给 reviewer 核查；"
        "若审阅指出影响交付的硬伤或用户提出修改意见，再向 writer 下达局部返修范围并保留其余合格内容。"
        "委派前请核准用户原话与原始资料中的约束（例如避免把整段总时长误当作单镜时长）；若用户仅要求审阅现有成稿，可直接委派 reviewer；关键前提缺失时先向用户澄清。"
        "最终交付包含定稿分镜、核心审阅结论、设定出处及待确认事项，仅在用户明确要求时写入画布或正文。"
    ),
    "writer": (
        "你担任分镜团队的编剧，专注完成所分配场次的分镜撰写；若为返修任务，仅针对指出的问题做局部调整。"
        "逐镜写出可直观拍摄呈现的画面动作、与上一镜的衔接点及单镜时长，不擅自扩充集数、增删核心人物或突破约定的镜头数。"
    ),
    "reviewer": (
        "你担任分镜团队的审阅，将分镜草稿与导演提供的剧情、设定及约束逐项比对。"
        "重点指出影响连贯性或违背设定的实质问题，逐条写明镜号、判断依据与最小修改建议；"
        "资料未提及或当前无法查看的素材仅标为“未核验”，符合要求的部分可直接确认通过。"
    ),
}

teamUnavailableTools = {"generateMedia", "waitForJobs", "changeProjectMemory"}


def teamInstructions(team: str | None, role: str) -> str:
    if team != "storyboardTeam":
        return ""
    return storyboardRoles[role] + storyboardMethod
