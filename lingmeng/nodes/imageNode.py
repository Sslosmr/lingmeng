"""普通图片节点：图片来源关系与输出；来源连线不复制或改变当前素材。"""

from typing import Literal

from lingmeng.nodes.nodeModels import EmptyConfig, NodeHandle, NodeState


class ImageNode(NodeState):
    type: Literal["remote-imageNode"]
    config: EmptyConfig

    @staticmethod
    def defaultConfig() -> EmptyConfig:
        return EmptyConfig()

    @staticmethod
    def handles() -> list[NodeHandle]:
        return [
            NodeHandle(id="in", type="target", dataType="IMAGE", label="来源图片"),
            NodeHandle(id="image", type="source", dataType="IMAGE", label="图片输出"),
        ]
