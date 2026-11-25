// Generated from tboardfs/proto/compat_pb2.py (TensorBoard 2.21.0).
// Full transitive closure of MetaGraphDef; field numbers are in wire order.
use super::{Cardinality::*, Field, Kind::*};

pub(super) const SCHEMA: &[&[Field]] = &[
    // 0: MetaGraphDef
    &[
        Field(1, Message(2), Present),
        Field(2, Message(1), Present),
        Field(3, Message(3), Present),
        Field(4, Message(4), Map),
        Field(5, Message(5), Map),
        Field(6, Message(6), Repeated),
        Field(7, Message(7), Present),
    ],
    // 1: GraphDef
    &[
        Field(1, Message(8), Repeated),
        Field(2, Message(9), Present),
        Field(3, Int32, Implicit),
        Field(4, Message(10), Present),
        Field(5, Message(11), Present),
    ],
    // 2: MetaGraphDef.MetaInfoDef
    &[
        Field(1, Text, Implicit),
        Field(2, Message(12), Present),
        Field(3, Message(13), Present),
        Field(4, Text, Repeated),
        Field(5, Text, Implicit),
        Field(6, Text, Implicit),
        Field(7, Bool, Implicit),
        Field(8, Message(14), Map),
    ],
    // 3: SaverDef
    &[
        Field(1, Text, Implicit),
        Field(2, Text, Implicit),
        Field(3, Text, Implicit),
        Field(4, Int32, Implicit),
        Field(5, Bool, Implicit),
        Field(6, Fixed32, Implicit),
        Field(7, Int32, Implicit),
    ],
    // 4: MetaGraphDef.CollectionDefEntry
    &[Field(1, Text, Implicit), Field(2, Message(15), Present)],
    // 5: MetaGraphDef.SignatureDefEntry
    &[Field(1, Text, Implicit), Field(2, Message(16), Present)],
    // 6: AssetFileDef
    &[Field(1, Message(17), Present), Field(2, Text, Implicit)],
    // 7: SavedObjectGraph
    &[Field(1, Message(18), Repeated), Field(2, Message(19), Map)],
    // 8: NodeDef
    &[
        Field(1, Text, Implicit),
        Field(2, Text, Implicit),
        Field(3, Text, Repeated),
        Field(4, Text, Implicit),
        Field(5, Message(20), Map),
        Field(6, Message(21), Present),
        Field(7, Message(22), Present),
    ],
    // 9: FunctionDefLibrary
    &[
        Field(1, Message(23), Repeated),
        Field(2, Message(24), Repeated),
        Field(3, Message(25), Repeated),
    ],
    // 10: VersionDef
    &[
        Field(1, Int32, Implicit),
        Field(2, Int32, Implicit),
        Field(3, Int32, Packed),
    ],
    // 11: GraphDebugInfo
    &[
        Field(1, Text, Repeated),
        Field(2, Message(26), Map),
        Field(4, Message(27), Map),
        Field(5, Message(28), Map),
        Field(6, Message(29), Map),
    ],
    // 12: OpList
    &[Field(1, Message(30), Repeated)],
    // 13: google.protobuf.Any
    &[Field(1, Text, Implicit), Field(2, Bytes, Implicit)],
    // 14: MetaGraphDef.MetaInfoDef.FunctionAliasesEntry
    &[Field(1, Text, Implicit), Field(2, Text, Implicit)],
    // 15: CollectionDef
    &[
        Field(1, Message(31), Oneof(0)),
        Field(2, Message(32), Oneof(0)),
        Field(3, Message(33), Oneof(0)),
        Field(4, Message(34), Oneof(0)),
        Field(5, Message(35), Oneof(0)),
    ],
    // 16: SignatureDef
    &[
        Field(1, Message(36), Map),
        Field(2, Message(37), Map),
        Field(3, Text, Implicit),
        Field(4, Message(38), Map),
    ],
    // 17: TensorInfo
    &[
        Field(1, Text, Oneof(0)),
        Field(2, Int32, Implicit),
        Field(3, Message(39), Present),
        Field(4, Message(40), Oneof(0)),
        Field(5, Message(41), Oneof(0)),
    ],
    // 18: SavedObject
    &[
        Field(1, Message(42), Repeated),
        Field(3, Message(43), Repeated),
        Field(4, Message(44), Oneof(0)),
        Field(5, Message(45), Oneof(0)),
        Field(6, Message(46), Oneof(0)),
        Field(7, Message(47), Oneof(0)),
        Field(8, Message(48), Oneof(0)),
        Field(9, Message(49), Oneof(0)),
        Field(10, Message(50), Oneof(0)),
        Field(11, Message(51), Map),
        Field(12, Message(52), Oneof(0)),
        Field(13, Text, Implicit),
        Field(14, Message(13), Present),
        Field(15, Message(42), Repeated),
        Field(16, Text, Implicit),
    ],
    // 19: SavedObjectGraph.ConcreteFunctionsEntry
    &[Field(1, Text, Implicit), Field(2, Message(53), Present)],
    // 20: NodeDef.AttrEntry
    &[Field(1, Text, Implicit), Field(2, Message(54), Present)],
    // 21: NodeDef.ExperimentalDebugInfo
    &[Field(1, Text, Repeated), Field(2, Text, Repeated)],
    // 22: FullTypeDef
    &[
        Field(1, Int32, Implicit),
        Field(2, Message(22), Repeated),
        Field(3, Text, Oneof(0)),
        Field(4, Varint, Oneof(0)),
    ],
    // 23: FunctionDef
    &[
        Field(1, Message(30), Present),
        Field(3, Message(8), Repeated),
        Field(4, Message(55), Map),
        Field(5, Message(56), Map),
        Field(6, Message(57), Map),
        Field(7, Message(58), Map),
        Field(8, Message(59), Map),
    ],
    // 24: GradientDef
    &[Field(1, Text, Implicit), Field(2, Text, Implicit)],
    // 25: RegisteredGradient
    &[Field(1, Text, Implicit), Field(2, Text, Implicit)],
    // 26: GraphDebugInfo.TracesEntry
    &[Field(1, Text, Present), Field(2, Message(60), Present)],
    // 27: GraphDebugInfo.FramesByIdEntry
    &[Field(1, Fixed64, Present), Field(2, Message(61), Present)],
    // 28: GraphDebugInfo.NameToTraceIdEntry
    &[Field(1, Text, Present), Field(2, Fixed64, Present)],
    // 29: GraphDebugInfo.TracesByIdEntry
    &[Field(1, Fixed64, Present), Field(2, Message(60), Present)],
    // 30: OpDef
    &[
        Field(1, Text, Implicit),
        Field(2, Message(62), Repeated),
        Field(3, Message(62), Repeated),
        Field(4, Message(63), Repeated),
        Field(5, Text, Implicit),
        Field(6, Text, Implicit),
        Field(8, Message(64), Present),
        Field(16, Bool, Implicit),
        Field(17, Bool, Implicit),
        Field(18, Bool, Implicit),
        Field(19, Bool, Implicit),
        Field(20, Text, Repeated),
        Field(21, Bool, Implicit),
    ],
    // 31: CollectionDef.NodeList
    &[Field(1, Text, Repeated)],
    // 32: CollectionDef.BytesList
    &[Field(1, Bytes, Repeated)],
    // 33: CollectionDef.Int64List
    &[Field(1, Varint, Packed)],
    // 34: CollectionDef.FloatList
    &[Field(1, Fixed32, Packed)],
    // 35: CollectionDef.AnyList
    &[Field(1, Message(13), Repeated)],
    // 36: SignatureDef.InputsEntry
    &[Field(1, Text, Implicit), Field(2, Message(17), Present)],
    // 37: SignatureDef.OutputsEntry
    &[Field(1, Text, Implicit), Field(2, Message(17), Present)],
    // 38: SignatureDef.DefaultsEntry
    &[Field(1, Text, Implicit), Field(2, Message(65), Present)],
    // 39: TensorShapeProto
    &[Field(2, Message(66), Repeated), Field(3, Bool, Implicit)],
    // 40: TensorInfo.CooSparse
    &[
        Field(1, Text, Implicit),
        Field(2, Text, Implicit),
        Field(3, Text, Implicit),
    ],
    // 41: TensorInfo.CompositeTensor
    &[
        Field(1, Message(67), Present),
        Field(2, Message(17), Repeated),
    ],
    // 42: TrackableObjectGraph.TrackableObject.ObjectReference
    &[Field(1, Int32, Implicit), Field(2, Text, Implicit)],
    // 43: TrackableObjectGraph.TrackableObject.SlotVariableReference
    &[
        Field(1, Int32, Implicit),
        Field(2, Text, Implicit),
        Field(3, Int32, Implicit),
    ],
    // 44: SavedUserObject
    &[
        Field(1, Text, Implicit),
        Field(2, Message(10), Present),
        Field(3, Text, Implicit),
    ],
    // 45: SavedAsset
    &[Field(1, Int32, Implicit)],
    // 46: SavedFunction
    &[Field(1, Text, Repeated), Field(2, Message(68), Present)],
    // 47: SavedVariable
    &[
        Field(1, Int32, Implicit),
        Field(2, Message(39), Present),
        Field(3, Bool, Implicit),
        Field(4, Int32, Implicit),
        Field(5, Int32, Implicit),
        Field(6, Text, Implicit),
        Field(7, Text, Implicit),
        Field(8, Message(47), Repeated),
    ],
    // 48: SavedBareConcreteFunction
    &[
        Field(1, Text, Implicit),
        Field(2, Text, Repeated),
        Field(3, Varint, Implicit),
        Field(4, Message(68), Present),
    ],
    // 49: SavedConstant
    &[Field(1, Text, Implicit)],
    // 50: SavedResource
    &[Field(1, Text, Implicit)],
    // 51: SavedObject.SaveableObjectsEntry
    &[Field(1, Text, Implicit), Field(2, Message(69), Present)],
    // 52: CapturedTensor
    &[Field(1, Text, Implicit), Field(2, Text, Implicit)],
    // 53: SavedConcreteFunction
    &[
        Field(2, Int32, Packed),
        Field(3, Message(70), Present),
        Field(4, Message(70), Present),
    ],
    // 54: AttrValue
    &[
        Field(1, Message(71), Oneof(0)),
        Field(2, Bytes, Oneof(0)),
        Field(3, Varint, Oneof(0)),
        Field(4, Fixed32, Oneof(0)),
        Field(5, Bool, Oneof(0)),
        Field(6, Int32, Oneof(0)),
        Field(7, Message(39), Oneof(0)),
        Field(8, Message(65), Oneof(0)),
        Field(9, Text, Oneof(0)),
        Field(10, Message(72), Oneof(0)),
    ],
    // 55: FunctionDef.RetEntry
    &[Field(1, Text, Implicit), Field(2, Text, Implicit)],
    // 56: FunctionDef.AttrEntry
    &[Field(1, Text, Implicit), Field(2, Message(54), Present)],
    // 57: FunctionDef.ControlRetEntry
    &[Field(1, Text, Implicit), Field(2, Text, Implicit)],
    // 58: FunctionDef.ArgAttrEntry
    &[Field(1, Uint32, Implicit), Field(2, Message(73), Present)],
    // 59: FunctionDef.ResourceArgUniqueIdEntry
    &[Field(1, Uint32, Implicit), Field(2, Uint32, Implicit)],
    // 60: GraphDebugInfo.StackTrace
    &[Field(1, Message(61), Repeated), Field(2, Fixed64, Packed)],
    // 61: GraphDebugInfo.FileLineCol
    &[
        Field(1, Int32, Present),
        Field(2, Int32, Present),
        Field(3, Int32, Present),
        Field(4, Text, Present),
        Field(5, Text, Present),
    ],
    // 62: OpDef.ArgDef
    &[
        Field(1, Text, Implicit),
        Field(2, Text, Implicit),
        Field(3, Int32, Implicit),
        Field(4, Text, Implicit),
        Field(5, Text, Implicit),
        Field(6, Text, Implicit),
        Field(7, Message(74), Repeated),
        Field(16, Bool, Implicit),
        Field(17, Message(22), Present),
    ],
    // 63: OpDef.AttrDef
    &[
        Field(1, Text, Implicit),
        Field(2, Text, Implicit),
        Field(3, Message(54), Present),
        Field(4, Text, Implicit),
        Field(5, Bool, Implicit),
        Field(6, Varint, Implicit),
        Field(7, Message(54), Present),
    ],
    // 64: OpDeprecation
    &[Field(1, Int32, Implicit), Field(2, Text, Implicit)],
    // 65: TensorProto
    &[
        Field(1, Int32, Implicit),
        Field(2, Message(39), Present),
        Field(3, Int32, Implicit),
        Field(4, Bytes, Implicit),
        Field(5, Fixed32, Packed),
        Field(6, Fixed64, Packed),
        Field(7, Int32, Packed),
        Field(8, Bytes, Repeated),
        Field(9, Fixed32, Packed),
        Field(10, Varint, Packed),
        Field(11, Bool, Packed),
        Field(12, Fixed64, Packed),
        Field(13, Int32, Packed),
        Field(14, Message(75), Repeated),
        Field(15, Message(76), Repeated),
        Field(16, Uint32, Packed),
        Field(17, Varint, Packed),
        Field(18, Bytes, Implicit),
    ],
    // 66: TensorShapeProto.Dim
    &[Field(1, Varint, Implicit), Field(2, Text, Implicit)],
    // 67: TypeSpecProto
    &[
        Field(1, Int32, Implicit),
        Field(2, Message(70), Present),
        Field(3, Text, Implicit),
        Field(4, Int32, Implicit),
    ],
    // 68: FunctionSpec
    &[
        Field(1, Message(70), Present),
        Field(2, Bool, Implicit),
        Field(5, Message(70), Present),
        Field(6, Int32, Implicit),
    ],
    // 69: SaveableObject
    &[Field(2, Int32, Implicit), Field(3, Int32, Implicit)],
    // 70: StructuredValue
    &[
        Field(1, Message(77), Oneof(0)),
        Field(11, Fixed64, Oneof(0)),
        Field(12, SInt64, Oneof(0)),
        Field(13, Text, Oneof(0)),
        Field(14, Bool, Oneof(0)),
        Field(31, Message(39), Oneof(0)),
        Field(32, Int32, Oneof(0)),
        Field(33, Message(78), Oneof(0)),
        Field(34, Message(67), Oneof(0)),
        Field(35, Message(79), Oneof(0)),
        Field(51, Message(80), Oneof(0)),
        Field(52, Message(81), Oneof(0)),
        Field(53, Message(82), Oneof(0)),
        Field(54, Message(83), Oneof(0)),
        Field(55, Message(65), Oneof(0)),
        Field(56, Message(65), Oneof(0)),
    ],
    // 71: AttrValue.ListValue
    &[
        Field(2, Bytes, Repeated),
        Field(3, Varint, Packed),
        Field(4, Fixed32, Packed),
        Field(5, Bool, Packed),
        Field(6, Int32, Packed),
        Field(7, Message(39), Repeated),
        Field(8, Message(65), Repeated),
        Field(9, Message(72), Repeated),
    ],
    // 72: NameAttrList
    &[Field(1, Text, Implicit), Field(2, Message(84), Map)],
    // 73: FunctionDef.ArgAttrs
    &[Field(1, Message(85), Map)],
    // 74: ResourceHandleProto.DtypeAndShape
    &[Field(1, Int32, Implicit), Field(2, Message(39), Present)],
    // 75: ResourceHandleProto
    &[
        Field(1, Text, Implicit),
        Field(2, Text, Implicit),
        Field(3, Text, Implicit),
        Field(4, Varint, Implicit),
        Field(5, Text, Implicit),
        Field(6, Message(74), Repeated),
    ],
    // 76: VariantTensorDataProto
    &[
        Field(1, Text, Implicit),
        Field(2, Bytes, Implicit),
        Field(3, Message(65), Repeated),
    ],
    // 77: NoneValue
    &[],
    // 78: TensorSpecProto
    &[
        Field(1, Text, Implicit),
        Field(2, Message(39), Present),
        Field(3, Int32, Implicit),
    ],
    // 79: BoundedTensorSpecProto
    &[
        Field(1, Text, Implicit),
        Field(2, Message(39), Present),
        Field(3, Int32, Implicit),
        Field(4, Message(65), Present),
        Field(5, Message(65), Present),
    ],
    // 80: ListValue
    &[Field(1, Message(70), Repeated)],
    // 81: TupleValue
    &[Field(1, Message(70), Repeated)],
    // 82: DictValue
    &[Field(1, Message(86), Map)],
    // 83: NamedTupleValue
    &[Field(1, Text, Implicit), Field(2, Message(87), Repeated)],
    // 84: NameAttrList.AttrEntry
    &[Field(1, Text, Implicit), Field(2, Message(54), Present)],
    // 85: FunctionDef.ArgAttrs.AttrEntry
    &[Field(1, Text, Implicit), Field(2, Message(54), Present)],
    // 86: DictValue.FieldsEntry
    &[Field(1, Text, Implicit), Field(2, Message(70), Present)],
    // 87: PairValue
    &[Field(1, Text, Implicit), Field(2, Message(70), Present)],
];
