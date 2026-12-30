"""普通音频节点只提供素材输出；截取和变速留在后续批次。"""

from typing import Literal

from lingmeng.nodes.nodeModels import EmptyConfig, NodeHandle, NodeState


class AudioNode(NodeState):
    type: Literal["remote-audioNode"]
    config: EmptyConfig

    @staticmethod
    def defaultConfig() -> EmptyConfig:
        return EmptyConfig()

    @staticmethod
    def handles() -> list[NodeHandle]:
        return [NodeHandle(id="audio", type="source", dataType="AUDIO", label="音频输出")]
