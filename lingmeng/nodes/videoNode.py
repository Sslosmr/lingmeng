"""普通视频节点只提供素材输出；剪辑和截帧留在后续批次。"""

from typing import Literal

from lingmeng.nodes.nodeModels import EmptyConfig, NodeHandle, NodeState


class VideoNode(NodeState):
    type: Literal["remote-videoNode"]
    config: EmptyConfig

    @staticmethod
    def defaultConfig() -> EmptyConfig:
        return EmptyConfig()

    @staticmethod
    def handles() -> list[NodeHandle]:
        return [NodeHandle(id="video", type="source", dataType="VIDEO", label="视频输出")]
