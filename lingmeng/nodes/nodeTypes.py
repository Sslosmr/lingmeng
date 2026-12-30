"""已开放节点与配置的联合类型；具体节点不反向导入此汇总模块。"""

from lingmeng.nodes.nodeModels import EmptyConfig
from lingmeng.nodes.audioGenerationNode import AudioGenerationConfig, AudioGenerationNode, MusicEditConfig, SpeechConfig
from lingmeng.nodes.audioNode import AudioNode
from lingmeng.nodes.director3dNode import Director3dConfig, Director3dNode
from lingmeng.nodes.imageGenerationNode import ImageGenerationConfig, ImageGenerationNode
from lingmeng.nodes.imageNode import ImageNode
from lingmeng.nodes.textNode import TextNode
from lingmeng.nodes.videoGenerationNode import VideoGenerationConfig, VideoGenerationNode
from lingmeng.nodes.videoNode import VideoNode


CanvasNode = TextNode | ImageNode | VideoNode | AudioNode | ImageGenerationNode | VideoGenerationNode | AudioGenerationNode | Director3dNode
NodeConfig = EmptyConfig | ImageGenerationConfig | VideoGenerationConfig | AudioGenerationConfig | SpeechConfig | MusicEditConfig | Director3dConfig
