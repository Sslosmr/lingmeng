"""已开放节点与配置的联合类型；具体节点不反向导入此汇总模块。"""

from nodeModels import EmptyConfig
from nodes.audioGenerationNode import AudioGenerationConfig, AudioGenerationNode, MusicEditConfig, SpeechConfig
from nodes.audioNode import AudioNode
from nodes.director3dNode import Director3dConfig, Director3dNode
from nodes.imageGenerationNode import ImageGenerationConfig, ImageGenerationNode
from nodes.imageNode import ImageNode
from nodes.textNode import TextNode
from nodes.videoGenerationNode import VideoGenerationConfig, VideoGenerationNode
from nodes.videoNode import VideoNode


CanvasNode = TextNode | ImageNode | VideoNode | AudioNode | ImageGenerationNode | VideoGenerationNode | AudioGenerationNode | Director3dNode
NodeConfig = EmptyConfig | ImageGenerationConfig | VideoGenerationConfig | AudioGenerationConfig | SpeechConfig | MusicEditConfig | Director3dConfig
