"""3D 导演台的场景、动画与编辑配置；渲染由节点插件负责。"""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, StrictBool, field_serializer, field_validator, model_validator
from pydantic_core import PydanticCustomError

from lingmeng.nodes.nodeModels import DataModel, NodeHandle, NodeState, Utf8Text


Coordinate = Annotated[float, Field(strict=True, ge=-10000, le=10000)]
Intensity = Annotated[float, Field(strict=True, ge=0, le=100)]
FrameTime = Annotated[float, Field(strict=True, ge=0, le=300)]
ObjectId = Annotated[Utf8Text, Field(min_length=1, max_length=100)]
Color = Annotated[Utf8Text, Field(pattern=r"^#[0-9a-fA-F]{6}$")]
Joint = Literal[
    "hips", "spine", "neck", "head", "leftShoulder", "leftElbow", "leftWrist", "rightShoulder", "rightElbow", "rightWrist",
    "leftHip", "leftKnee", "leftAnkle", "rightHip", "rightKnee", "rightAnkle",
]


class CameraVector(DataModel):
    x: Coordinate
    y: Coordinate
    z: Coordinate


class CameraView(DataModel):
    position: CameraVector
    fov: Annotated[float, Field(strict=True, ge=10, le=120)]
    near: Annotated[float, Field(strict=True, ge=0.01, le=10)]
    far: Annotated[float, Field(strict=True, ge=20, le=10000)]


class CameraControls(DataModel):
    target: CameraVector


class CameraViewState(DataModel):
    camera: CameraView
    controls: CameraControls


class CameraAnchor(CameraViewState):
    id: UUID
    time: FrameTime


class SceneLight(DataModel):
    type: Literal["ambient", "directional", "point", "spot", "hemisphere"]
    color: Color
    intensity: Intensity
    position: CameraVector | None = None
    target: CameraVector | None = None


class SceneBackground(DataModel):
    background: Color


class SceneConfig(CameraViewState):
    scene: SceneBackground
    lights: list[SceneLight] = Field(max_length=16)


class ObjectRotation(DataModel):
    rotationX: Coordinate
    rotationY: Coordinate
    rotationZ: Coordinate


class ObjectScale(DataModel):
    scaleX: Coordinate
    scaleY: Coordinate
    scaleZ: Coordinate


class SceneMaterial(DataModel):
    type: Literal["standard", "basic", "phong", "lambert"]
    color: Color
    roughness: Annotated[float, Field(strict=True, ge=0, le=1)] | None = None
    metalness: Annotated[float, Field(strict=True, ge=0, le=1)] | None = None
    opacity: Annotated[float, Field(strict=True, ge=0, le=1)] | None = None
    transparent: StrictBool | None = None
    wireframe: StrictBool | None = None


class SceneObject(DataModel):
    threeJsonId: ObjectId
    name: Annotated[Utf8Text, Field(max_length=100)] | None = None
    objType: Literal["box", "sphere", "cylinder", "cone", "ring", "torus", "capsule", "plane", "mannequin"]
    geometry: dict[Annotated[str, Field(pattern=r"^[a-zA-Z]+$")], Annotated[float, Field(strict=True, ge=0, le=10000)] | StrictBool]
    position: CameraVector
    rotation: ObjectRotation | None = None
    scale: ObjectScale | None = None
    pose: dict[Joint, CameraVector] | None = None
    hiddenParts: list[Joint] | None = Field(default=None, max_length=16)
    material: SceneMaterial

    @model_validator(mode="after")
    def validateObject(self) -> "SceneObject":
        if self.objType != "mannequin" and (self.pose is not None or self.hiddenParts is not None):
            raise ValueError("仅人偶支持关节姿态和部位隐藏")
        for key, size in self.geometry.items():
            if key in {"constructor", "prototype"}:
                raise ValueError("几何参数名称无效")
            if "segments" in key.lower() and (isinstance(size, bool) or not 1 <= size <= 64 or size % 1):
                raise ValueError("细分段数必须是 1～64 的整数")
        return self


class SceneDocument(DataModel):
    version: Literal["next"]
    sceneConfig: SceneConfig
    objectList: list[SceneObject] = Field(max_length=200)


class ObjectFrame(DataModel):
    time: FrameTime
    position: CameraVector | None = None
    rotation: CameraVector
    scale: CameraVector | None = None


class ObjectTrack(DataModel):
    objectId: ObjectId
    joint: Joint | None = None
    frames: list[ObjectFrame] = Field(min_length=2, max_length=120)


class CameraFrame(DataModel):
    time: FrameTime
    view: CameraViewState
    easing: Literal["linear", "smooth", "cut"]


class DirectorPlan(DataModel):
    id: UUID
    name: Annotated[Utf8Text, Field(min_length=1, max_length=80)]
    instruction: Annotated[Utf8Text, Field(max_length=32768)] | None = None
    duration: Annotated[float, Field(strict=True, ge=0.2, le=300)]
    tracks: list[ObjectTrack] = Field(max_length=200)
    cameraFrames: list[CameraFrame] = Field(min_length=1, max_length=120)

    @model_validator(mode="after")
    def validateFrames(self) -> "DirectorPlan":
        identities = {(track.objectId, track.joint) for track in self.tracks}
        if len(identities) != len(self.tracks) or sum(len(track.frames) for track in self.tracks) > 2000:
            raise ValueError("动画轨道重复或超过 2000 个关键帧")
        for frames in [self.cameraFrames, *(track.frames for track in self.tracks)]:
            times = [frame.time for frame in frames]
            if times[0] != 0 or times[-1] > self.duration or any(left >= right for left, right in zip(times, times[1:])):
                raise ValueError("关键帧时间须从 0 开始、严格递增且不超过方案时长")
        if any(track.joint and any(frame.position or frame.scale for frame in track.frames) for track in self.tracks):
            raise ValueError("关节动画仅支持旋转")
        return self


class DirectorDocument(DataModel):
    version: Literal[1]
    scene: SceneDocument
    plans: list[DirectorPlan]

    @model_validator(mode="after")
    def validateDocument(self) -> "DirectorDocument":
        objects = {item.threeJsonId: item.objType for item in self.scene.objectList}
        if len(objects) != len(self.scene.objectList) or len({plan.id for plan in self.plans}) != len(self.plans):
            raise ValueError("场景物体或方案 ID 不能重复")
        for plan in self.plans:
            for track in plan.tracks:
                if track.objectId not in objects or (track.joint and objects[track.objectId] != "mannequin"):
                    raise ValueError("动画轨道引用了不存在的物体或无效关节")
        if len(self.model_dump_json(exclude_none=True).encode()) > 1048576:
            raise PydanticCustomError("payloadTooLarge", "3D 场景与方案不能超过 1 MiB")
        return self


class LightingSettings(DataModel):
    globalEnabled: StrictBool
    globalIntensity: Intensity
    sunEnabled: StrictBool
    azimuth: Annotated[float, Field(strict=True, ge=0, le=360)]
    elevation: Annotated[float, Field(strict=True, ge=-90, le=90)]
    color: Color
    intensity: Intensity


class SceneSettings(DataModel):
    gridVisible: StrictBool
    skyVisible: StrictBool


class Director3dConfig(DataModel):
    # 尚未生成过场景的节点沿用有序人偶 ID；生成后以完整文档为准。
    mannequinIds: list[UUID] = Field(default_factory=list, max_length=200)
    anchors: list[CameraAnchor] = Field(default_factory=list, max_length=100)
    lighting: LightingSettings | None = None
    sceneSettings: SceneSettings | None = None
    document: DirectorDocument | None = None
    selectedPlanId: UUID | None = None

    @field_validator("mannequinIds", "anchors")
    @classmethod
    def requireUniqueIds(cls, values: list[UUID] | list[CameraAnchor]) -> list[UUID] | list[CameraAnchor]:
        ids = {value.id if isinstance(value, CameraAnchor) else value for value in values}
        if len(ids) != len(values):
            raise ValueError("人偶或关键帧 ID 不能重复")
        return values

    @model_validator(mode="after")
    def validateSelection(self) -> "Director3dConfig":
        if self.selectedPlanId and (not self.document or not any(plan.id == self.selectedPlanId for plan in self.document.plans)):
            raise ValueError("选中的 3D 方案不存在")
        return self

    @field_serializer("document")
    def serializeDocument(self, document: DirectorDocument | None) -> dict | None:
        return document.model_dump(mode="json", exclude_none=True) if document else None


class Director3dNode(NodeState):
    type: Literal["remote-director3dNode"]
    config: Director3dConfig

    @staticmethod
    def handles() -> list[NodeHandle]:
        return [NodeHandle(id="in", type="target", dataType=["STRING", "IMAGE", "VIDEO"], label="文本、图片、视频输入")]
