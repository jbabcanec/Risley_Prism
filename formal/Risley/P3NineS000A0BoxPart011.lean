import Risley.P3NineS000A0BoxPart010

namespace Risley.P3NineS000A0Box

open Risley.OpticalExpr Risley.RationalEnclosure Risley.OpticalEnclosure

set_option maxRecDepth 100000

set_option maxHeartbeats 0

set_option linter.style.longLine false

set_option linter.style.setOption false

theorem derivative_1116_3 : e1116.diff ⟨3, by decide⟩ = e12812 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1115_3) (congrArg (Expr.smartMul e1115) derivative_158_3)).trans (by with_unfolding_all rfl)

theorem derivative_1117_3 : e1117.diff ⟨3, by decide⟩ = e12813 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1111_3) (congrArg (Expr.smartMul e1111) derivative_143_3)).trans (by with_unfolding_all rfl)

theorem derivative_1118_3 : e1118.diff ⟨3, by decide⟩ = e12814 := (congrArg₂ Expr.smartAdd derivative_1116_3 derivative_1117_3).trans (by with_unfolding_all rfl)

theorem derivative_1119_3 : e1119.diff ⟨3, by decide⟩ = e12817 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1118_3) (congrArg (Expr.smartMul e1118) derivative_172_3)).trans (by with_unfolding_all rfl)

theorem derivative_1120_3 : e1120.diff ⟨3, by decide⟩ = e12818 := (congrArg₂ Expr.smartAdd derivative_1110_3 derivative_1119_3).trans (by with_unfolding_all rfl)

theorem derivative_1121_3 : e1121.diff ⟨3, by decide⟩ = e12821 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1120_3) (congrArg (Expr.smartMul e1120) derivative_253_3)).trans (by with_unfolding_all rfl)

theorem derivative_1122_3 : e1122.diff ⟨3, by decide⟩ = e12824 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1121_3) (congrArg (Expr.smartMul e1121) derivative_179_3)).trans (by with_unfolding_all rfl)

theorem derivative_1123_3 : e1123.diff ⟨3, by decide⟩ = e12827 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1115_3) (congrArg (Expr.smartMul e1115) derivative_154_3)).trans (by with_unfolding_all rfl)

theorem derivative_1124_3 : e1124.diff ⟨3, by decide⟩ = e12830 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1105_3) (congrArg (Expr.smartMul e1105) derivative_165_3)).trans (by with_unfolding_all rfl)

theorem derivative_1125_3 : e1125.diff ⟨3, by decide⟩ = e12831 := (congrArg₂ Expr.smartAdd derivative_1123_3 derivative_1124_3).trans (by with_unfolding_all rfl)

theorem derivative_1126_3 : e1126.diff ⟨3, by decide⟩ = e12834 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1125_3) (congrArg (Expr.smartMul e1125) derivative_181_3)).trans (by with_unfolding_all rfl)

theorem derivative_1127_3 : e1127.diff ⟨3, by decide⟩ = e12835 := (congrArg₂ Expr.smartAdd derivative_1122_3 derivative_1126_3).trans (by with_unfolding_all rfl)

theorem derivative_1128_3 : e1128.diff ⟨3, by decide⟩ = e12838 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1127_3) (congrArg (Expr.smartMul e1127) derivative_186_3)).trans (by with_unfolding_all rfl)

theorem derivative_1129_3 : e1129.diff ⟨3, by decide⟩ = e12839 := (congrArg₂ Expr.smartAdd derivative_1108_3 derivative_1128_3).trans (by with_unfolding_all rfl)

theorem derivative_1130_3 : e1130.diff ⟨3, by decide⟩ = e12842 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1118_3) (congrArg (Expr.smartMul e1118) derivative_263_3)).trans (by with_unfolding_all rfl)

theorem derivative_1131_3 : e1131.diff ⟨3, by decide⟩ = e12845 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1130_3) (congrArg (Expr.smartMul e1130) derivative_176_3)).trans (by with_unfolding_all rfl)

theorem derivative_1132_3 : e1132.diff ⟨3, by decide⟩ = e12846 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1111_3) (congrArg (Expr.smartMul e1111) derivative_158_3)).trans (by with_unfolding_all rfl)

theorem derivative_1133_3 : e1133.diff ⟨3, by decide⟩ = e12847 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1115_3) (congrArg (Expr.smartMul e1115) derivative_143_3)).trans (by with_unfolding_all rfl)

theorem derivative_1134_3 : e1134.diff ⟨3, by decide⟩ = e12848 := (congrArg Expr.smartNeg derivative_1133_3).trans (by with_unfolding_all rfl)

theorem derivative_1135_3 : e1135.diff ⟨3, by decide⟩ = e12849 := (congrArg₂ Expr.smartAdd derivative_1132_3 derivative_1134_3).trans (by with_unfolding_all rfl)

theorem derivative_1136_3 : e1136.diff ⟨3, by decide⟩ = e12852 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1135_3) (congrArg (Expr.smartMul e1135) derivative_177_3)).trans (by with_unfolding_all rfl)

theorem derivative_1137_3 : e1137.diff ⟨3, by decide⟩ = e12853 := (congrArg₂ Expr.smartAdd derivative_1131_3 derivative_1136_3).trans (by with_unfolding_all rfl)

theorem derivative_1138_3 : e1138.diff ⟨3, by decide⟩ = e12854 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1137_3) (congrArg (Expr.smartMul e1137) derivative_188_3)).trans (by with_unfolding_all rfl)

theorem derivative_1139_3 : e1139.diff ⟨3, by decide⟩ = e12855 := (congrArg₂ Expr.smartAdd derivative_1129_3 derivative_1138_3).trans (by with_unfolding_all rfl)

theorem derivative_1104_4 : e1104.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_4 derivative_149_4).trans (by with_unfolding_all rfl)

theorem derivative_1105_4 : e1105.diff ⟨4, by decide⟩ = e12856 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1104_4) (congrArg (Expr.smartMul e1104) derivative_245_4)).trans (by with_unfolding_all rfl)

theorem derivative_1106_4 : e1106.diff ⟨4, by decide⟩ = e12859 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1105_4) (congrArg (Expr.smartMul e1105) derivative_243_4)).trans (by with_unfolding_all rfl)

theorem derivative_1107_4 : e1107.diff ⟨4, by decide⟩ = e12862 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1106_4) (congrArg (Expr.smartMul e1106) derivative_183_4)).trans (by with_unfolding_all rfl)

theorem derivative_1108_4 : e1108.diff ⟨4, by decide⟩ = e12865 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1107_4) (congrArg (Expr.smartMul e1107) derivative_182_4)).trans (by with_unfolding_all rfl)

theorem derivative_1109_4 : e1109.diff ⟨4, by decide⟩ = e12866 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1105_4) (congrArg (Expr.smartMul e1105) derivative_158_4)).trans (by with_unfolding_all rfl)

theorem derivative_1110_4 : e1110.diff ⟨4, by decide⟩ = e12869 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1109_4) (congrArg (Expr.smartMul e1109) derivative_168_4)).trans (by with_unfolding_all rfl)

theorem derivative_1111_4 : e1111.diff ⟨4, by decide⟩ = e12870 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1105_4) (congrArg (Expr.smartMul e1105) derivative_143_4)).trans (by with_unfolding_all rfl)

theorem derivative_1112_4 : e1112.diff ⟨4, by decide⟩ = e12873 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1111_4) (congrArg (Expr.smartMul e1111) derivative_161_4)).trans (by with_unfolding_all rfl)

theorem derivative_1113_4 : e1113.diff ⟨4, by decide⟩ = e12874 := (congrArg₂ Expr.smartAdd derivative_1112_4 derivative_1112_4).trans (by with_unfolding_all rfl)

theorem derivative_1114_4 : e1114.diff ⟨4, by decide⟩ = e12875 := (congrArg Expr.smartNeg derivative_1113_4).trans (by with_unfolding_all rfl)

theorem derivative_1115_4 : e1115.diff ⟨4, by decide⟩ = e12878 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1114_4) (congrArg (Expr.smartMul e1114) derivative_260_4)).trans (by with_unfolding_all rfl)

theorem derivative_1116_4 : e1116.diff ⟨4, by decide⟩ = e12879 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1115_4) (congrArg (Expr.smartMul e1115) derivative_158_4)).trans (by with_unfolding_all rfl)

theorem derivative_1117_4 : e1117.diff ⟨4, by decide⟩ = e12880 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1111_4) (congrArg (Expr.smartMul e1111) derivative_143_4)).trans (by with_unfolding_all rfl)

theorem derivative_1118_4 : e1118.diff ⟨4, by decide⟩ = e12881 := (congrArg₂ Expr.smartAdd derivative_1116_4 derivative_1117_4).trans (by with_unfolding_all rfl)

theorem derivative_1119_4 : e1119.diff ⟨4, by decide⟩ = e12884 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1118_4) (congrArg (Expr.smartMul e1118) derivative_172_4)).trans (by with_unfolding_all rfl)

theorem derivative_1120_4 : e1120.diff ⟨4, by decide⟩ = e12885 := (congrArg₂ Expr.smartAdd derivative_1110_4 derivative_1119_4).trans (by with_unfolding_all rfl)

theorem derivative_1121_4 : e1121.diff ⟨4, by decide⟩ = e12888 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1120_4) (congrArg (Expr.smartMul e1120) derivative_253_4)).trans (by with_unfolding_all rfl)

theorem derivative_1122_4 : e1122.diff ⟨4, by decide⟩ = e12891 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1121_4) (congrArg (Expr.smartMul e1121) derivative_179_4)).trans (by with_unfolding_all rfl)

theorem derivative_1123_4 : e1123.diff ⟨4, by decide⟩ = e12894 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1115_4) (congrArg (Expr.smartMul e1115) derivative_154_4)).trans (by with_unfolding_all rfl)

theorem derivative_1124_4 : e1124.diff ⟨4, by decide⟩ = e12897 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1105_4) (congrArg (Expr.smartMul e1105) derivative_165_4)).trans (by with_unfolding_all rfl)

theorem derivative_1125_4 : e1125.diff ⟨4, by decide⟩ = e12898 := (congrArg₂ Expr.smartAdd derivative_1123_4 derivative_1124_4).trans (by with_unfolding_all rfl)

theorem derivative_1126_4 : e1126.diff ⟨4, by decide⟩ = e12901 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1125_4) (congrArg (Expr.smartMul e1125) derivative_181_4)).trans (by with_unfolding_all rfl)

theorem derivative_1127_4 : e1127.diff ⟨4, by decide⟩ = e12902 := (congrArg₂ Expr.smartAdd derivative_1122_4 derivative_1126_4).trans (by with_unfolding_all rfl)

theorem derivative_1128_4 : e1128.diff ⟨4, by decide⟩ = e12905 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1127_4) (congrArg (Expr.smartMul e1127) derivative_186_4)).trans (by with_unfolding_all rfl)

theorem derivative_1129_4 : e1129.diff ⟨4, by decide⟩ = e12906 := (congrArg₂ Expr.smartAdd derivative_1108_4 derivative_1128_4).trans (by with_unfolding_all rfl)

theorem derivative_1130_4 : e1130.diff ⟨4, by decide⟩ = e12909 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1118_4) (congrArg (Expr.smartMul e1118) derivative_263_4)).trans (by with_unfolding_all rfl)

theorem derivative_1131_4 : e1131.diff ⟨4, by decide⟩ = e12912 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1130_4) (congrArg (Expr.smartMul e1130) derivative_176_4)).trans (by with_unfolding_all rfl)

theorem derivative_1132_4 : e1132.diff ⟨4, by decide⟩ = e12913 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1111_4) (congrArg (Expr.smartMul e1111) derivative_158_4)).trans (by with_unfolding_all rfl)

theorem derivative_1133_4 : e1133.diff ⟨4, by decide⟩ = e12914 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1115_4) (congrArg (Expr.smartMul e1115) derivative_143_4)).trans (by with_unfolding_all rfl)

theorem derivative_1134_4 : e1134.diff ⟨4, by decide⟩ = e12915 := (congrArg Expr.smartNeg derivative_1133_4).trans (by with_unfolding_all rfl)

theorem derivative_1135_4 : e1135.diff ⟨4, by decide⟩ = e12916 := (congrArg₂ Expr.smartAdd derivative_1132_4 derivative_1134_4).trans (by with_unfolding_all rfl)

theorem derivative_1136_4 : e1136.diff ⟨4, by decide⟩ = e12919 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1135_4) (congrArg (Expr.smartMul e1135) derivative_177_4)).trans (by with_unfolding_all rfl)

theorem derivative_1137_4 : e1137.diff ⟨4, by decide⟩ = e12920 := (congrArg₂ Expr.smartAdd derivative_1131_4 derivative_1136_4).trans (by with_unfolding_all rfl)

theorem derivative_1138_4 : e1138.diff ⟨4, by decide⟩ = e12921 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1137_4) (congrArg (Expr.smartMul e1137) derivative_188_4)).trans (by with_unfolding_all rfl)

theorem derivative_1139_4 : e1139.diff ⟨4, by decide⟩ = e12922 := (congrArg₂ Expr.smartAdd derivative_1129_4 derivative_1138_4).trans (by with_unfolding_all rfl)

theorem derivative_1104_5 : e1104.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_5 derivative_149_5).trans (by with_unfolding_all rfl)

theorem derivative_1105_5 : e1105.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1104_5) (congrArg (Expr.smartMul e1104) derivative_245_5)).trans (by with_unfolding_all rfl)

theorem derivative_1106_5 : e1106.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1105_5) (congrArg (Expr.smartMul e1105) derivative_243_5)).trans (by with_unfolding_all rfl)

theorem derivative_1107_5 : e1107.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1106_5) (congrArg (Expr.smartMul e1106) derivative_183_5)).trans (by with_unfolding_all rfl)

theorem derivative_1108_5 : e1108.diff ⟨5, by decide⟩ = e12923 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1107_5) (congrArg (Expr.smartMul e1107) derivative_182_5)).trans (by with_unfolding_all rfl)

theorem derivative_1109_5 : e1109.diff ⟨5, by decide⟩ = e12924 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1105_5) (congrArg (Expr.smartMul e1105) derivative_158_5)).trans (by with_unfolding_all rfl)

theorem derivative_1110_5 : e1110.diff ⟨5, by decide⟩ = e12927 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1109_5) (congrArg (Expr.smartMul e1109) derivative_168_5)).trans (by with_unfolding_all rfl)

theorem derivative_1111_5 : e1111.diff ⟨5, by decide⟩ = e12928 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1105_5) (congrArg (Expr.smartMul e1105) derivative_143_5)).trans (by with_unfolding_all rfl)

theorem derivative_1112_5 : e1112.diff ⟨5, by decide⟩ = e12931 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1111_5) (congrArg (Expr.smartMul e1111) derivative_161_5)).trans (by with_unfolding_all rfl)

theorem derivative_1113_5 : e1113.diff ⟨5, by decide⟩ = e12932 := (congrArg₂ Expr.smartAdd derivative_1112_5 derivative_1112_5).trans (by with_unfolding_all rfl)

theorem derivative_1114_5 : e1114.diff ⟨5, by decide⟩ = e12933 := (congrArg Expr.smartNeg derivative_1113_5).trans (by with_unfolding_all rfl)

theorem derivative_1115_5 : e1115.diff ⟨5, by decide⟩ = e12936 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1114_5) (congrArg (Expr.smartMul e1114) derivative_260_5)).trans (by with_unfolding_all rfl)

theorem derivative_1116_5 : e1116.diff ⟨5, by decide⟩ = e12939 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1115_5) (congrArg (Expr.smartMul e1115) derivative_158_5)).trans (by with_unfolding_all rfl)

theorem derivative_1117_5 : e1117.diff ⟨5, by decide⟩ = e12942 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1111_5) (congrArg (Expr.smartMul e1111) derivative_143_5)).trans (by with_unfolding_all rfl)

theorem derivative_1118_5 : e1118.diff ⟨5, by decide⟩ = e12943 := (congrArg₂ Expr.smartAdd derivative_1116_5 derivative_1117_5).trans (by with_unfolding_all rfl)

theorem derivative_1119_5 : e1119.diff ⟨5, by decide⟩ = e12946 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1118_5) (congrArg (Expr.smartMul e1118) derivative_172_5)).trans (by with_unfolding_all rfl)

theorem derivative_1120_5 : e1120.diff ⟨5, by decide⟩ = e12947 := (congrArg₂ Expr.smartAdd derivative_1110_5 derivative_1119_5).trans (by with_unfolding_all rfl)

theorem derivative_1121_5 : e1121.diff ⟨5, by decide⟩ = e12950 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1120_5) (congrArg (Expr.smartMul e1120) derivative_253_5)).trans (by with_unfolding_all rfl)

theorem derivative_1122_5 : e1122.diff ⟨5, by decide⟩ = e12953 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1121_5) (congrArg (Expr.smartMul e1121) derivative_179_5)).trans (by with_unfolding_all rfl)

theorem derivative_1123_5 : e1123.diff ⟨5, by decide⟩ = e12954 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1115_5) (congrArg (Expr.smartMul e1115) derivative_154_5)).trans (by with_unfolding_all rfl)

theorem derivative_1124_5 : e1124.diff ⟨5, by decide⟩ = e12955 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1105_5) (congrArg (Expr.smartMul e1105) derivative_165_5)).trans (by with_unfolding_all rfl)

theorem derivative_1125_5 : e1125.diff ⟨5, by decide⟩ = e12956 := (congrArg₂ Expr.smartAdd derivative_1123_5 derivative_1124_5).trans (by with_unfolding_all rfl)

theorem derivative_1126_5 : e1126.diff ⟨5, by decide⟩ = e12959 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1125_5) (congrArg (Expr.smartMul e1125) derivative_181_5)).trans (by with_unfolding_all rfl)

theorem derivative_1127_5 : e1127.diff ⟨5, by decide⟩ = e12960 := (congrArg₂ Expr.smartAdd derivative_1122_5 derivative_1126_5).trans (by with_unfolding_all rfl)

theorem derivative_1128_5 : e1128.diff ⟨5, by decide⟩ = e12961 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1127_5) (congrArg (Expr.smartMul e1127) derivative_186_5)).trans (by with_unfolding_all rfl)

theorem derivative_1129_5 : e1129.diff ⟨5, by decide⟩ = e12962 := (congrArg₂ Expr.smartAdd derivative_1108_5 derivative_1128_5).trans (by with_unfolding_all rfl)

theorem derivative_1130_5 : e1130.diff ⟨5, by decide⟩ = e12965 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1118_5) (congrArg (Expr.smartMul e1118) derivative_263_5)).trans (by with_unfolding_all rfl)

theorem derivative_1131_5 : e1131.diff ⟨5, by decide⟩ = e12968 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1130_5) (congrArg (Expr.smartMul e1130) derivative_176_5)).trans (by with_unfolding_all rfl)

theorem derivative_1132_5 : e1132.diff ⟨5, by decide⟩ = e12971 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1111_5) (congrArg (Expr.smartMul e1111) derivative_158_5)).trans (by with_unfolding_all rfl)

theorem derivative_1133_5 : e1133.diff ⟨5, by decide⟩ = e12974 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1115_5) (congrArg (Expr.smartMul e1115) derivative_143_5)).trans (by with_unfolding_all rfl)

theorem derivative_1134_5 : e1134.diff ⟨5, by decide⟩ = e12975 := (congrArg Expr.smartNeg derivative_1133_5).trans (by with_unfolding_all rfl)

theorem derivative_1135_5 : e1135.diff ⟨5, by decide⟩ = e12976 := (congrArg₂ Expr.smartAdd derivative_1132_5 derivative_1134_5).trans (by with_unfolding_all rfl)

theorem derivative_1136_5 : e1136.diff ⟨5, by decide⟩ = e12979 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1135_5) (congrArg (Expr.smartMul e1135) derivative_177_5)).trans (by with_unfolding_all rfl)

theorem derivative_1137_5 : e1137.diff ⟨5, by decide⟩ = e12980 := (congrArg₂ Expr.smartAdd derivative_1131_5 derivative_1136_5).trans (by with_unfolding_all rfl)

theorem derivative_1138_5 : e1138.diff ⟨5, by decide⟩ = e12981 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1137_5) (congrArg (Expr.smartMul e1137) derivative_188_5)).trans (by with_unfolding_all rfl)

theorem derivative_1139_5 : e1139.diff ⟨5, by decide⟩ = e12982 := (congrArg₂ Expr.smartAdd derivative_1129_5 derivative_1138_5).trans (by with_unfolding_all rfl)

theorem derivative_1104_6 : e1104.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_6 derivative_149_6).trans (by with_unfolding_all rfl)

theorem derivative_1105_6 : e1105.diff ⟨6, by decide⟩ = e12983 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1104_6) (congrArg (Expr.smartMul e1104) derivative_245_6)).trans (by with_unfolding_all rfl)

theorem derivative_1106_6 : e1106.diff ⟨6, by decide⟩ = e12986 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1105_6) (congrArg (Expr.smartMul e1105) derivative_243_6)).trans (by with_unfolding_all rfl)

theorem derivative_1107_6 : e1107.diff ⟨6, by decide⟩ = e12989 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1106_6) (congrArg (Expr.smartMul e1106) derivative_183_6)).trans (by with_unfolding_all rfl)

theorem derivative_1108_6 : e1108.diff ⟨6, by decide⟩ = e12992 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1107_6) (congrArg (Expr.smartMul e1107) derivative_182_6)).trans (by with_unfolding_all rfl)

theorem derivative_1109_6 : e1109.diff ⟨6, by decide⟩ = e12993 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1105_6) (congrArg (Expr.smartMul e1105) derivative_158_6)).trans (by with_unfolding_all rfl)

theorem derivative_1110_6 : e1110.diff ⟨6, by decide⟩ = e12996 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1109_6) (congrArg (Expr.smartMul e1109) derivative_168_6)).trans (by with_unfolding_all rfl)

theorem derivative_1111_6 : e1111.diff ⟨6, by decide⟩ = e12997 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1105_6) (congrArg (Expr.smartMul e1105) derivative_143_6)).trans (by with_unfolding_all rfl)

theorem derivative_1112_6 : e1112.diff ⟨6, by decide⟩ = e13000 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1111_6) (congrArg (Expr.smartMul e1111) derivative_161_6)).trans (by with_unfolding_all rfl)

theorem derivative_1113_6 : e1113.diff ⟨6, by decide⟩ = e13001 := (congrArg₂ Expr.smartAdd derivative_1112_6 derivative_1112_6).trans (by with_unfolding_all rfl)

theorem derivative_1114_6 : e1114.diff ⟨6, by decide⟩ = e13002 := (congrArg Expr.smartNeg derivative_1113_6).trans (by with_unfolding_all rfl)

theorem derivative_1115_6 : e1115.diff ⟨6, by decide⟩ = e13005 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1114_6) (congrArg (Expr.smartMul e1114) derivative_260_6)).trans (by with_unfolding_all rfl)

theorem derivative_1116_6 : e1116.diff ⟨6, by decide⟩ = e13006 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1115_6) (congrArg (Expr.smartMul e1115) derivative_158_6)).trans (by with_unfolding_all rfl)

theorem derivative_1117_6 : e1117.diff ⟨6, by decide⟩ = e13007 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1111_6) (congrArg (Expr.smartMul e1111) derivative_143_6)).trans (by with_unfolding_all rfl)

theorem derivative_1118_6 : e1118.diff ⟨6, by decide⟩ = e13008 := (congrArg₂ Expr.smartAdd derivative_1116_6 derivative_1117_6).trans (by with_unfolding_all rfl)

theorem derivative_1119_6 : e1119.diff ⟨6, by decide⟩ = e13011 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1118_6) (congrArg (Expr.smartMul e1118) derivative_172_6)).trans (by with_unfolding_all rfl)

theorem derivative_1120_6 : e1120.diff ⟨6, by decide⟩ = e13012 := (congrArg₂ Expr.smartAdd derivative_1110_6 derivative_1119_6).trans (by with_unfolding_all rfl)

theorem derivative_1121_6 : e1121.diff ⟨6, by decide⟩ = e13015 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1120_6) (congrArg (Expr.smartMul e1120) derivative_253_6)).trans (by with_unfolding_all rfl)

theorem derivative_1122_6 : e1122.diff ⟨6, by decide⟩ = e13018 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1121_6) (congrArg (Expr.smartMul e1121) derivative_179_6)).trans (by with_unfolding_all rfl)

theorem derivative_1123_6 : e1123.diff ⟨6, by decide⟩ = e13021 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1115_6) (congrArg (Expr.smartMul e1115) derivative_154_6)).trans (by with_unfolding_all rfl)

theorem derivative_1124_6 : e1124.diff ⟨6, by decide⟩ = e13024 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1105_6) (congrArg (Expr.smartMul e1105) derivative_165_6)).trans (by with_unfolding_all rfl)

theorem derivative_1125_6 : e1125.diff ⟨6, by decide⟩ = e13025 := (congrArg₂ Expr.smartAdd derivative_1123_6 derivative_1124_6).trans (by with_unfolding_all rfl)

theorem derivative_1126_6 : e1126.diff ⟨6, by decide⟩ = e13028 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1125_6) (congrArg (Expr.smartMul e1125) derivative_181_6)).trans (by with_unfolding_all rfl)

theorem derivative_1127_6 : e1127.diff ⟨6, by decide⟩ = e13029 := (congrArg₂ Expr.smartAdd derivative_1122_6 derivative_1126_6).trans (by with_unfolding_all rfl)

theorem derivative_1128_6 : e1128.diff ⟨6, by decide⟩ = e13032 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1127_6) (congrArg (Expr.smartMul e1127) derivative_186_6)).trans (by with_unfolding_all rfl)

theorem derivative_1129_6 : e1129.diff ⟨6, by decide⟩ = e13033 := (congrArg₂ Expr.smartAdd derivative_1108_6 derivative_1128_6).trans (by with_unfolding_all rfl)

theorem derivative_1130_6 : e1130.diff ⟨6, by decide⟩ = e13036 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1118_6) (congrArg (Expr.smartMul e1118) derivative_263_6)).trans (by with_unfolding_all rfl)

theorem derivative_1131_6 : e1131.diff ⟨6, by decide⟩ = e13039 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1130_6) (congrArg (Expr.smartMul e1130) derivative_176_6)).trans (by with_unfolding_all rfl)

theorem derivative_1132_6 : e1132.diff ⟨6, by decide⟩ = e13040 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1111_6) (congrArg (Expr.smartMul e1111) derivative_158_6)).trans (by with_unfolding_all rfl)

theorem derivative_1133_6 : e1133.diff ⟨6, by decide⟩ = e13041 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1115_6) (congrArg (Expr.smartMul e1115) derivative_143_6)).trans (by with_unfolding_all rfl)

theorem derivative_1134_6 : e1134.diff ⟨6, by decide⟩ = e13042 := (congrArg Expr.smartNeg derivative_1133_6).trans (by with_unfolding_all rfl)

theorem derivative_1135_6 : e1135.diff ⟨6, by decide⟩ = e13043 := (congrArg₂ Expr.smartAdd derivative_1132_6 derivative_1134_6).trans (by with_unfolding_all rfl)

theorem derivative_1136_6 : e1136.diff ⟨6, by decide⟩ = e13046 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1135_6) (congrArg (Expr.smartMul e1135) derivative_177_6)).trans (by with_unfolding_all rfl)

theorem derivative_1137_6 : e1137.diff ⟨6, by decide⟩ = e13047 := (congrArg₂ Expr.smartAdd derivative_1131_6 derivative_1136_6).trans (by with_unfolding_all rfl)

theorem derivative_1138_6 : e1138.diff ⟨6, by decide⟩ = e13048 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1137_6) (congrArg (Expr.smartMul e1137) derivative_188_6)).trans (by with_unfolding_all rfl)

theorem derivative_1139_6 : e1139.diff ⟨6, by decide⟩ = e13049 := (congrArg₂ Expr.smartAdd derivative_1129_6 derivative_1138_6).trans (by with_unfolding_all rfl)

theorem derivative_1104_7 : e1104.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_7 derivative_149_7).trans (by with_unfolding_all rfl)

theorem derivative_1105_7 : e1105.diff ⟨7, by decide⟩ = e13050 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1104_7) (congrArg (Expr.smartMul e1104) derivative_245_7)).trans (by with_unfolding_all rfl)

theorem derivative_1106_7 : e1106.diff ⟨7, by decide⟩ = e13053 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1105_7) (congrArg (Expr.smartMul e1105) derivative_243_7)).trans (by with_unfolding_all rfl)

theorem derivative_1107_7 : e1107.diff ⟨7, by decide⟩ = e13056 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1106_7) (congrArg (Expr.smartMul e1106) derivative_183_7)).trans (by with_unfolding_all rfl)

theorem derivative_1108_7 : e1108.diff ⟨7, by decide⟩ = e13059 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1107_7) (congrArg (Expr.smartMul e1107) derivative_182_7)).trans (by with_unfolding_all rfl)

theorem derivative_1109_7 : e1109.diff ⟨7, by decide⟩ = e13060 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1105_7) (congrArg (Expr.smartMul e1105) derivative_158_7)).trans (by with_unfolding_all rfl)

theorem derivative_1110_7 : e1110.diff ⟨7, by decide⟩ = e13063 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1109_7) (congrArg (Expr.smartMul e1109) derivative_168_7)).trans (by with_unfolding_all rfl)

theorem derivative_1111_7 : e1111.diff ⟨7, by decide⟩ = e13064 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1105_7) (congrArg (Expr.smartMul e1105) derivative_143_7)).trans (by with_unfolding_all rfl)

theorem derivative_1112_7 : e1112.diff ⟨7, by decide⟩ = e13067 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1111_7) (congrArg (Expr.smartMul e1111) derivative_161_7)).trans (by with_unfolding_all rfl)

theorem derivative_1113_7 : e1113.diff ⟨7, by decide⟩ = e13068 := (congrArg₂ Expr.smartAdd derivative_1112_7 derivative_1112_7).trans (by with_unfolding_all rfl)

theorem derivative_1114_7 : e1114.diff ⟨7, by decide⟩ = e13069 := (congrArg Expr.smartNeg derivative_1113_7).trans (by with_unfolding_all rfl)

theorem derivative_1115_7 : e1115.diff ⟨7, by decide⟩ = e13072 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1114_7) (congrArg (Expr.smartMul e1114) derivative_260_7)).trans (by with_unfolding_all rfl)

theorem derivative_1116_7 : e1116.diff ⟨7, by decide⟩ = e13073 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1115_7) (congrArg (Expr.smartMul e1115) derivative_158_7)).trans (by with_unfolding_all rfl)

theorem derivative_1117_7 : e1117.diff ⟨7, by decide⟩ = e13074 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1111_7) (congrArg (Expr.smartMul e1111) derivative_143_7)).trans (by with_unfolding_all rfl)

theorem derivative_1118_7 : e1118.diff ⟨7, by decide⟩ = e13075 := (congrArg₂ Expr.smartAdd derivative_1116_7 derivative_1117_7).trans (by with_unfolding_all rfl)

theorem derivative_1119_7 : e1119.diff ⟨7, by decide⟩ = e13078 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1118_7) (congrArg (Expr.smartMul e1118) derivative_172_7)).trans (by with_unfolding_all rfl)

theorem derivative_1120_7 : e1120.diff ⟨7, by decide⟩ = e13079 := (congrArg₂ Expr.smartAdd derivative_1110_7 derivative_1119_7).trans (by with_unfolding_all rfl)

theorem derivative_1121_7 : e1121.diff ⟨7, by decide⟩ = e13082 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1120_7) (congrArg (Expr.smartMul e1120) derivative_253_7)).trans (by with_unfolding_all rfl)

theorem derivative_1122_7 : e1122.diff ⟨7, by decide⟩ = e13085 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1121_7) (congrArg (Expr.smartMul e1121) derivative_179_7)).trans (by with_unfolding_all rfl)

theorem derivative_1123_7 : e1123.diff ⟨7, by decide⟩ = e13088 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1115_7) (congrArg (Expr.smartMul e1115) derivative_154_7)).trans (by with_unfolding_all rfl)

theorem derivative_1124_7 : e1124.diff ⟨7, by decide⟩ = e13091 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1105_7) (congrArg (Expr.smartMul e1105) derivative_165_7)).trans (by with_unfolding_all rfl)

theorem derivative_1125_7 : e1125.diff ⟨7, by decide⟩ = e13092 := (congrArg₂ Expr.smartAdd derivative_1123_7 derivative_1124_7).trans (by with_unfolding_all rfl)

theorem derivative_1126_7 : e1126.diff ⟨7, by decide⟩ = e13095 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1125_7) (congrArg (Expr.smartMul e1125) derivative_181_7)).trans (by with_unfolding_all rfl)

theorem derivative_1127_7 : e1127.diff ⟨7, by decide⟩ = e13096 := (congrArg₂ Expr.smartAdd derivative_1122_7 derivative_1126_7).trans (by with_unfolding_all rfl)

theorem derivative_1128_7 : e1128.diff ⟨7, by decide⟩ = e13099 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1127_7) (congrArg (Expr.smartMul e1127) derivative_186_7)).trans (by with_unfolding_all rfl)

theorem derivative_1129_7 : e1129.diff ⟨7, by decide⟩ = e13100 := (congrArg₂ Expr.smartAdd derivative_1108_7 derivative_1128_7).trans (by with_unfolding_all rfl)

theorem derivative_1130_7 : e1130.diff ⟨7, by decide⟩ = e13103 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1118_7) (congrArg (Expr.smartMul e1118) derivative_263_7)).trans (by with_unfolding_all rfl)

theorem derivative_1131_7 : e1131.diff ⟨7, by decide⟩ = e13106 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1130_7) (congrArg (Expr.smartMul e1130) derivative_176_7)).trans (by with_unfolding_all rfl)

theorem derivative_1132_7 : e1132.diff ⟨7, by decide⟩ = e13107 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1111_7) (congrArg (Expr.smartMul e1111) derivative_158_7)).trans (by with_unfolding_all rfl)

theorem derivative_1133_7 : e1133.diff ⟨7, by decide⟩ = e13108 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1115_7) (congrArg (Expr.smartMul e1115) derivative_143_7)).trans (by with_unfolding_all rfl)

theorem derivative_1134_7 : e1134.diff ⟨7, by decide⟩ = e13109 := (congrArg Expr.smartNeg derivative_1133_7).trans (by with_unfolding_all rfl)

theorem derivative_1135_7 : e1135.diff ⟨7, by decide⟩ = e13110 := (congrArg₂ Expr.smartAdd derivative_1132_7 derivative_1134_7).trans (by with_unfolding_all rfl)

theorem derivative_1136_7 : e1136.diff ⟨7, by decide⟩ = e13113 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1135_7) (congrArg (Expr.smartMul e1135) derivative_177_7)).trans (by with_unfolding_all rfl)

theorem derivative_1137_7 : e1137.diff ⟨7, by decide⟩ = e13114 := (congrArg₂ Expr.smartAdd derivative_1131_7 derivative_1136_7).trans (by with_unfolding_all rfl)

theorem derivative_1138_7 : e1138.diff ⟨7, by decide⟩ = e13115 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1137_7) (congrArg (Expr.smartMul e1137) derivative_188_7)).trans (by with_unfolding_all rfl)

theorem derivative_1139_7 : e1139.diff ⟨7, by decide⟩ = e13116 := (congrArg₂ Expr.smartAdd derivative_1129_7 derivative_1138_7).trans (by with_unfolding_all rfl)

theorem derivative_1104_8 : e1104.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_8 derivative_149_8).trans (by with_unfolding_all rfl)

theorem derivative_1105_8 : e1105.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1104_8) (congrArg (Expr.smartMul e1104) derivative_245_8)).trans (by with_unfolding_all rfl)

theorem derivative_1106_8 : e1106.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1105_8) (congrArg (Expr.smartMul e1105) derivative_243_8)).trans (by with_unfolding_all rfl)

theorem derivative_1107_8 : e1107.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1106_8) (congrArg (Expr.smartMul e1106) derivative_183_8)).trans (by with_unfolding_all rfl)

theorem derivative_1108_8 : e1108.diff ⟨8, by decide⟩ = e13117 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1107_8) (congrArg (Expr.smartMul e1107) derivative_182_8)).trans (by with_unfolding_all rfl)

theorem derivative_1109_8 : e1109.diff ⟨8, by decide⟩ = e13118 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1105_8) (congrArg (Expr.smartMul e1105) derivative_158_8)).trans (by with_unfolding_all rfl)

theorem derivative_1110_8 : e1110.diff ⟨8, by decide⟩ = e13121 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1109_8) (congrArg (Expr.smartMul e1109) derivative_168_8)).trans (by with_unfolding_all rfl)

theorem derivative_1111_8 : e1111.diff ⟨8, by decide⟩ = e13122 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1105_8) (congrArg (Expr.smartMul e1105) derivative_143_8)).trans (by with_unfolding_all rfl)

theorem derivative_1112_8 : e1112.diff ⟨8, by decide⟩ = e13125 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1111_8) (congrArg (Expr.smartMul e1111) derivative_161_8)).trans (by with_unfolding_all rfl)

theorem derivative_1113_8 : e1113.diff ⟨8, by decide⟩ = e13126 := (congrArg₂ Expr.smartAdd derivative_1112_8 derivative_1112_8).trans (by with_unfolding_all rfl)

theorem derivative_1114_8 : e1114.diff ⟨8, by decide⟩ = e13127 := (congrArg Expr.smartNeg derivative_1113_8).trans (by with_unfolding_all rfl)

theorem derivative_1115_8 : e1115.diff ⟨8, by decide⟩ = e13130 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1114_8) (congrArg (Expr.smartMul e1114) derivative_260_8)).trans (by with_unfolding_all rfl)

theorem derivative_1116_8 : e1116.diff ⟨8, by decide⟩ = e13133 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1115_8) (congrArg (Expr.smartMul e1115) derivative_158_8)).trans (by with_unfolding_all rfl)

theorem derivative_1117_8 : e1117.diff ⟨8, by decide⟩ = e13136 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1111_8) (congrArg (Expr.smartMul e1111) derivative_143_8)).trans (by with_unfolding_all rfl)

theorem derivative_1118_8 : e1118.diff ⟨8, by decide⟩ = e13137 := (congrArg₂ Expr.smartAdd derivative_1116_8 derivative_1117_8).trans (by with_unfolding_all rfl)

theorem derivative_1119_8 : e1119.diff ⟨8, by decide⟩ = e13140 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1118_8) (congrArg (Expr.smartMul e1118) derivative_172_8)).trans (by with_unfolding_all rfl)

theorem derivative_1120_8 : e1120.diff ⟨8, by decide⟩ = e13141 := (congrArg₂ Expr.smartAdd derivative_1110_8 derivative_1119_8).trans (by with_unfolding_all rfl)

theorem derivative_1121_8 : e1121.diff ⟨8, by decide⟩ = e13144 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1120_8) (congrArg (Expr.smartMul e1120) derivative_253_8)).trans (by with_unfolding_all rfl)

theorem derivative_1122_8 : e1122.diff ⟨8, by decide⟩ = e13147 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1121_8) (congrArg (Expr.smartMul e1121) derivative_179_8)).trans (by with_unfolding_all rfl)

theorem derivative_1123_8 : e1123.diff ⟨8, by decide⟩ = e13148 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1115_8) (congrArg (Expr.smartMul e1115) derivative_154_8)).trans (by with_unfolding_all rfl)

theorem derivative_1124_8 : e1124.diff ⟨8, by decide⟩ = e13149 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1105_8) (congrArg (Expr.smartMul e1105) derivative_165_8)).trans (by with_unfolding_all rfl)

theorem derivative_1125_8 : e1125.diff ⟨8, by decide⟩ = e13150 := (congrArg₂ Expr.smartAdd derivative_1123_8 derivative_1124_8).trans (by with_unfolding_all rfl)

theorem derivative_1126_8 : e1126.diff ⟨8, by decide⟩ = e13153 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1125_8) (congrArg (Expr.smartMul e1125) derivative_181_8)).trans (by with_unfolding_all rfl)

theorem derivative_1127_8 : e1127.diff ⟨8, by decide⟩ = e13154 := (congrArg₂ Expr.smartAdd derivative_1122_8 derivative_1126_8).trans (by with_unfolding_all rfl)

theorem derivative_1128_8 : e1128.diff ⟨8, by decide⟩ = e13155 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1127_8) (congrArg (Expr.smartMul e1127) derivative_186_8)).trans (by with_unfolding_all rfl)

theorem derivative_1129_8 : e1129.diff ⟨8, by decide⟩ = e13156 := (congrArg₂ Expr.smartAdd derivative_1108_8 derivative_1128_8).trans (by with_unfolding_all rfl)

theorem derivative_1130_8 : e1130.diff ⟨8, by decide⟩ = e13159 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1118_8) (congrArg (Expr.smartMul e1118) derivative_263_8)).trans (by with_unfolding_all rfl)

theorem derivative_1131_8 : e1131.diff ⟨8, by decide⟩ = e13162 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1130_8) (congrArg (Expr.smartMul e1130) derivative_176_8)).trans (by with_unfolding_all rfl)

theorem derivative_1132_8 : e1132.diff ⟨8, by decide⟩ = e13165 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1111_8) (congrArg (Expr.smartMul e1111) derivative_158_8)).trans (by with_unfolding_all rfl)

theorem derivative_1133_8 : e1133.diff ⟨8, by decide⟩ = e13168 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1115_8) (congrArg (Expr.smartMul e1115) derivative_143_8)).trans (by with_unfolding_all rfl)

theorem derivative_1134_8 : e1134.diff ⟨8, by decide⟩ = e13169 := (congrArg Expr.smartNeg derivative_1133_8).trans (by with_unfolding_all rfl)

theorem derivative_1135_8 : e1135.diff ⟨8, by decide⟩ = e13170 := (congrArg₂ Expr.smartAdd derivative_1132_8 derivative_1134_8).trans (by with_unfolding_all rfl)

theorem derivative_1136_8 : e1136.diff ⟨8, by decide⟩ = e13173 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1135_8) (congrArg (Expr.smartMul e1135) derivative_177_8)).trans (by with_unfolding_all rfl)

theorem derivative_1137_8 : e1137.diff ⟨8, by decide⟩ = e13174 := (congrArg₂ Expr.smartAdd derivative_1131_8 derivative_1136_8).trans (by with_unfolding_all rfl)

theorem derivative_1138_8 : e1138.diff ⟨8, by decide⟩ = e13175 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1137_8) (congrArg (Expr.smartMul e1137) derivative_188_8)).trans (by with_unfolding_all rfl)

theorem derivative_1139_8 : e1139.diff ⟨8, by decide⟩ = e13176 := (congrArg₂ Expr.smartAdd derivative_1129_8 derivative_1138_8).trans (by with_unfolding_all rfl)

theorem derivative_1104_9 : e1104.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_9 derivative_149_9).trans (by with_unfolding_all rfl)

theorem derivative_1105_9 : e1105.diff ⟨9, by decide⟩ = e13177 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1104_9) (congrArg (Expr.smartMul e1104) derivative_245_9)).trans (by with_unfolding_all rfl)

theorem derivative_1106_9 : e1106.diff ⟨9, by decide⟩ = e13180 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1105_9) (congrArg (Expr.smartMul e1105) derivative_243_9)).trans (by with_unfolding_all rfl)

theorem derivative_1107_9 : e1107.diff ⟨9, by decide⟩ = e13183 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1106_9) (congrArg (Expr.smartMul e1106) derivative_183_9)).trans (by with_unfolding_all rfl)

theorem derivative_1108_9 : e1108.diff ⟨9, by decide⟩ = e13186 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1107_9) (congrArg (Expr.smartMul e1107) derivative_182_9)).trans (by with_unfolding_all rfl)

theorem derivative_1109_9 : e1109.diff ⟨9, by decide⟩ = e13187 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1105_9) (congrArg (Expr.smartMul e1105) derivative_158_9)).trans (by with_unfolding_all rfl)

theorem derivative_1110_9 : e1110.diff ⟨9, by decide⟩ = e13190 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1109_9) (congrArg (Expr.smartMul e1109) derivative_168_9)).trans (by with_unfolding_all rfl)

theorem derivative_1111_9 : e1111.diff ⟨9, by decide⟩ = e13191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1105_9) (congrArg (Expr.smartMul e1105) derivative_143_9)).trans (by with_unfolding_all rfl)

theorem derivative_1112_9 : e1112.diff ⟨9, by decide⟩ = e13194 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1111_9) (congrArg (Expr.smartMul e1111) derivative_161_9)).trans (by with_unfolding_all rfl)

theorem derivative_1113_9 : e1113.diff ⟨9, by decide⟩ = e13195 := (congrArg₂ Expr.smartAdd derivative_1112_9 derivative_1112_9).trans (by with_unfolding_all rfl)

theorem derivative_1114_9 : e1114.diff ⟨9, by decide⟩ = e13196 := (congrArg Expr.smartNeg derivative_1113_9).trans (by with_unfolding_all rfl)

theorem derivative_1115_9 : e1115.diff ⟨9, by decide⟩ = e13199 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1114_9) (congrArg (Expr.smartMul e1114) derivative_260_9)).trans (by with_unfolding_all rfl)

theorem derivative_1116_9 : e1116.diff ⟨9, by decide⟩ = e13200 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1115_9) (congrArg (Expr.smartMul e1115) derivative_158_9)).trans (by with_unfolding_all rfl)

theorem derivative_1117_9 : e1117.diff ⟨9, by decide⟩ = e13201 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1111_9) (congrArg (Expr.smartMul e1111) derivative_143_9)).trans (by with_unfolding_all rfl)

theorem derivative_1118_9 : e1118.diff ⟨9, by decide⟩ = e13202 := (congrArg₂ Expr.smartAdd derivative_1116_9 derivative_1117_9).trans (by with_unfolding_all rfl)

theorem derivative_1119_9 : e1119.diff ⟨9, by decide⟩ = e13205 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1118_9) (congrArg (Expr.smartMul e1118) derivative_172_9)).trans (by with_unfolding_all rfl)

theorem derivative_1120_9 : e1120.diff ⟨9, by decide⟩ = e13206 := (congrArg₂ Expr.smartAdd derivative_1110_9 derivative_1119_9).trans (by with_unfolding_all rfl)

theorem derivative_1121_9 : e1121.diff ⟨9, by decide⟩ = e13209 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1120_9) (congrArg (Expr.smartMul e1120) derivative_253_9)).trans (by with_unfolding_all rfl)

theorem derivative_1122_9 : e1122.diff ⟨9, by decide⟩ = e13212 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1121_9) (congrArg (Expr.smartMul e1121) derivative_179_9)).trans (by with_unfolding_all rfl)

theorem derivative_1123_9 : e1123.diff ⟨9, by decide⟩ = e13215 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1115_9) (congrArg (Expr.smartMul e1115) derivative_154_9)).trans (by with_unfolding_all rfl)

theorem derivative_1124_9 : e1124.diff ⟨9, by decide⟩ = e13218 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1105_9) (congrArg (Expr.smartMul e1105) derivative_165_9)).trans (by with_unfolding_all rfl)

theorem derivative_1125_9 : e1125.diff ⟨9, by decide⟩ = e13219 := (congrArg₂ Expr.smartAdd derivative_1123_9 derivative_1124_9).trans (by with_unfolding_all rfl)

theorem derivative_1126_9 : e1126.diff ⟨9, by decide⟩ = e13222 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1125_9) (congrArg (Expr.smartMul e1125) derivative_181_9)).trans (by with_unfolding_all rfl)

theorem derivative_1127_9 : e1127.diff ⟨9, by decide⟩ = e13223 := (congrArg₂ Expr.smartAdd derivative_1122_9 derivative_1126_9).trans (by with_unfolding_all rfl)

theorem derivative_1128_9 : e1128.diff ⟨9, by decide⟩ = e13226 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1127_9) (congrArg (Expr.smartMul e1127) derivative_186_9)).trans (by with_unfolding_all rfl)

theorem derivative_1129_9 : e1129.diff ⟨9, by decide⟩ = e13227 := (congrArg₂ Expr.smartAdd derivative_1108_9 derivative_1128_9).trans (by with_unfolding_all rfl)

theorem derivative_1130_9 : e1130.diff ⟨9, by decide⟩ = e13230 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1118_9) (congrArg (Expr.smartMul e1118) derivative_263_9)).trans (by with_unfolding_all rfl)

theorem derivative_1131_9 : e1131.diff ⟨9, by decide⟩ = e13233 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1130_9) (congrArg (Expr.smartMul e1130) derivative_176_9)).trans (by with_unfolding_all rfl)

theorem derivative_1132_9 : e1132.diff ⟨9, by decide⟩ = e13234 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1111_9) (congrArg (Expr.smartMul e1111) derivative_158_9)).trans (by with_unfolding_all rfl)

theorem derivative_1133_9 : e1133.diff ⟨9, by decide⟩ = e13235 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1115_9) (congrArg (Expr.smartMul e1115) derivative_143_9)).trans (by with_unfolding_all rfl)

theorem derivative_1134_9 : e1134.diff ⟨9, by decide⟩ = e13236 := (congrArg Expr.smartNeg derivative_1133_9).trans (by with_unfolding_all rfl)

theorem derivative_1135_9 : e1135.diff ⟨9, by decide⟩ = e13237 := (congrArg₂ Expr.smartAdd derivative_1132_9 derivative_1134_9).trans (by with_unfolding_all rfl)

theorem derivative_1136_9 : e1136.diff ⟨9, by decide⟩ = e13240 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1135_9) (congrArg (Expr.smartMul e1135) derivative_177_9)).trans (by with_unfolding_all rfl)

theorem derivative_1137_9 : e1137.diff ⟨9, by decide⟩ = e13241 := (congrArg₂ Expr.smartAdd derivative_1131_9 derivative_1136_9).trans (by with_unfolding_all rfl)

theorem derivative_1138_9 : e1138.diff ⟨9, by decide⟩ = e13242 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1137_9) (congrArg (Expr.smartMul e1137) derivative_188_9)).trans (by with_unfolding_all rfl)

theorem derivative_1139_9 : e1139.diff ⟨9, by decide⟩ = e13243 := (congrArg₂ Expr.smartAdd derivative_1129_9 derivative_1138_9).trans (by with_unfolding_all rfl)

theorem derivative_1104_10 : e1104.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_10 derivative_149_10).trans (by with_unfolding_all rfl)

theorem derivative_1105_10 : e1105.diff ⟨10, by decide⟩ = e13244 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1104_10) (congrArg (Expr.smartMul e1104) derivative_245_10)).trans (by with_unfolding_all rfl)

theorem derivative_1106_10 : e1106.diff ⟨10, by decide⟩ = e13247 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1105_10) (congrArg (Expr.smartMul e1105) derivative_243_10)).trans (by with_unfolding_all rfl)

theorem derivative_1107_10 : e1107.diff ⟨10, by decide⟩ = e13250 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1106_10) (congrArg (Expr.smartMul e1106) derivative_183_10)).trans (by with_unfolding_all rfl)

theorem derivative_1108_10 : e1108.diff ⟨10, by decide⟩ = e13253 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1107_10) (congrArg (Expr.smartMul e1107) derivative_182_10)).trans (by with_unfolding_all rfl)

theorem derivative_1109_10 : e1109.diff ⟨10, by decide⟩ = e13254 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1105_10) (congrArg (Expr.smartMul e1105) derivative_158_10)).trans (by with_unfolding_all rfl)

theorem derivative_1110_10 : e1110.diff ⟨10, by decide⟩ = e13257 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1109_10) (congrArg (Expr.smartMul e1109) derivative_168_10)).trans (by with_unfolding_all rfl)

theorem derivative_1111_10 : e1111.diff ⟨10, by decide⟩ = e13258 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1105_10) (congrArg (Expr.smartMul e1105) derivative_143_10)).trans (by with_unfolding_all rfl)

theorem derivative_1112_10 : e1112.diff ⟨10, by decide⟩ = e13261 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1111_10) (congrArg (Expr.smartMul e1111) derivative_161_10)).trans (by with_unfolding_all rfl)

theorem derivative_1113_10 : e1113.diff ⟨10, by decide⟩ = e13262 := (congrArg₂ Expr.smartAdd derivative_1112_10 derivative_1112_10).trans (by with_unfolding_all rfl)

theorem derivative_1114_10 : e1114.diff ⟨10, by decide⟩ = e13263 := (congrArg Expr.smartNeg derivative_1113_10).trans (by with_unfolding_all rfl)

theorem derivative_1115_10 : e1115.diff ⟨10, by decide⟩ = e13266 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1114_10) (congrArg (Expr.smartMul e1114) derivative_260_10)).trans (by with_unfolding_all rfl)

theorem derivative_1116_10 : e1116.diff ⟨10, by decide⟩ = e13267 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1115_10) (congrArg (Expr.smartMul e1115) derivative_158_10)).trans (by with_unfolding_all rfl)

theorem derivative_1117_10 : e1117.diff ⟨10, by decide⟩ = e13268 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1111_10) (congrArg (Expr.smartMul e1111) derivative_143_10)).trans (by with_unfolding_all rfl)

theorem derivative_1118_10 : e1118.diff ⟨10, by decide⟩ = e13269 := (congrArg₂ Expr.smartAdd derivative_1116_10 derivative_1117_10).trans (by with_unfolding_all rfl)

theorem derivative_1119_10 : e1119.diff ⟨10, by decide⟩ = e13272 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1118_10) (congrArg (Expr.smartMul e1118) derivative_172_10)).trans (by with_unfolding_all rfl)

theorem derivative_1120_10 : e1120.diff ⟨10, by decide⟩ = e13273 := (congrArg₂ Expr.smartAdd derivative_1110_10 derivative_1119_10).trans (by with_unfolding_all rfl)

theorem derivative_1121_10 : e1121.diff ⟨10, by decide⟩ = e13276 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1120_10) (congrArg (Expr.smartMul e1120) derivative_253_10)).trans (by with_unfolding_all rfl)

theorem derivative_1122_10 : e1122.diff ⟨10, by decide⟩ = e13279 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1121_10) (congrArg (Expr.smartMul e1121) derivative_179_10)).trans (by with_unfolding_all rfl)

theorem derivative_1123_10 : e1123.diff ⟨10, by decide⟩ = e13282 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1115_10) (congrArg (Expr.smartMul e1115) derivative_154_10)).trans (by with_unfolding_all rfl)

theorem derivative_1124_10 : e1124.diff ⟨10, by decide⟩ = e13285 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1105_10) (congrArg (Expr.smartMul e1105) derivative_165_10)).trans (by with_unfolding_all rfl)

theorem derivative_1125_10 : e1125.diff ⟨10, by decide⟩ = e13286 := (congrArg₂ Expr.smartAdd derivative_1123_10 derivative_1124_10).trans (by with_unfolding_all rfl)

theorem derivative_1126_10 : e1126.diff ⟨10, by decide⟩ = e13289 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1125_10) (congrArg (Expr.smartMul e1125) derivative_181_10)).trans (by with_unfolding_all rfl)

theorem derivative_1127_10 : e1127.diff ⟨10, by decide⟩ = e13290 := (congrArg₂ Expr.smartAdd derivative_1122_10 derivative_1126_10).trans (by with_unfolding_all rfl)

theorem derivative_1128_10 : e1128.diff ⟨10, by decide⟩ = e13293 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1127_10) (congrArg (Expr.smartMul e1127) derivative_186_10)).trans (by with_unfolding_all rfl)

theorem derivative_1129_10 : e1129.diff ⟨10, by decide⟩ = e13294 := (congrArg₂ Expr.smartAdd derivative_1108_10 derivative_1128_10).trans (by with_unfolding_all rfl)

theorem derivative_1130_10 : e1130.diff ⟨10, by decide⟩ = e13297 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1118_10) (congrArg (Expr.smartMul e1118) derivative_263_10)).trans (by with_unfolding_all rfl)

theorem derivative_1131_10 : e1131.diff ⟨10, by decide⟩ = e13300 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1130_10) (congrArg (Expr.smartMul e1130) derivative_176_10)).trans (by with_unfolding_all rfl)

theorem derivative_1132_10 : e1132.diff ⟨10, by decide⟩ = e13301 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1111_10) (congrArg (Expr.smartMul e1111) derivative_158_10)).trans (by with_unfolding_all rfl)

theorem derivative_1133_10 : e1133.diff ⟨10, by decide⟩ = e13302 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1115_10) (congrArg (Expr.smartMul e1115) derivative_143_10)).trans (by with_unfolding_all rfl)

theorem derivative_1134_10 : e1134.diff ⟨10, by decide⟩ = e13303 := (congrArg Expr.smartNeg derivative_1133_10).trans (by with_unfolding_all rfl)

theorem derivative_1135_10 : e1135.diff ⟨10, by decide⟩ = e13304 := (congrArg₂ Expr.smartAdd derivative_1132_10 derivative_1134_10).trans (by with_unfolding_all rfl)

theorem derivative_1136_10 : e1136.diff ⟨10, by decide⟩ = e13307 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1135_10) (congrArg (Expr.smartMul e1135) derivative_177_10)).trans (by with_unfolding_all rfl)

theorem derivative_1137_10 : e1137.diff ⟨10, by decide⟩ = e13308 := (congrArg₂ Expr.smartAdd derivative_1131_10 derivative_1136_10).trans (by with_unfolding_all rfl)

theorem derivative_1138_10 : e1138.diff ⟨10, by decide⟩ = e13309 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1137_10) (congrArg (Expr.smartMul e1137) derivative_188_10)).trans (by with_unfolding_all rfl)

theorem derivative_1139_10 : e1139.diff ⟨10, by decide⟩ = e13310 := (congrArg₂ Expr.smartAdd derivative_1129_10 derivative_1138_10).trans (by with_unfolding_all rfl)

theorem derivative_1104_11 : e1104.diff ⟨11, by decide⟩ = e10610 := (congrArg₂ Expr.smartAdd derivative_149_11 derivative_149_11).trans (by with_unfolding_all rfl)

theorem derivative_1105_11 : e1105.diff ⟨11, by decide⟩ = e13313 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1104_11) (congrArg (Expr.smartMul e1104) derivative_245_11)).trans (by with_unfolding_all rfl)

theorem derivative_1106_11 : e1106.diff ⟨11, by decide⟩ = e13316 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1105_11) (congrArg (Expr.smartMul e1105) derivative_243_11)).trans (by with_unfolding_all rfl)

theorem derivative_1107_11 : e1107.diff ⟨11, by decide⟩ = e13317 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1106_11) (congrArg (Expr.smartMul e1106) derivative_183_11)).trans (by with_unfolding_all rfl)

theorem derivative_1108_11 : e1108.diff ⟨11, by decide⟩ = e13320 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1107_11) (congrArg (Expr.smartMul e1107) derivative_182_11)).trans (by with_unfolding_all rfl)

theorem derivative_1109_11 : e1109.diff ⟨11, by decide⟩ = e13321 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1105_11) (congrArg (Expr.smartMul e1105) derivative_158_11)).trans (by with_unfolding_all rfl)

theorem derivative_1110_11 : e1110.diff ⟨11, by decide⟩ = e13324 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1109_11) (congrArg (Expr.smartMul e1109) derivative_168_11)).trans (by with_unfolding_all rfl)

theorem derivative_1111_11 : e1111.diff ⟨11, by decide⟩ = e13325 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1105_11) (congrArg (Expr.smartMul e1105) derivative_143_11)).trans (by with_unfolding_all rfl)

theorem derivative_1112_11 : e1112.diff ⟨11, by decide⟩ = e13328 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1111_11) (congrArg (Expr.smartMul e1111) derivative_161_11)).trans (by with_unfolding_all rfl)

theorem derivative_1113_11 : e1113.diff ⟨11, by decide⟩ = e13329 := (congrArg₂ Expr.smartAdd derivative_1112_11 derivative_1112_11).trans (by with_unfolding_all rfl)

theorem derivative_1114_11 : e1114.diff ⟨11, by decide⟩ = e13330 := (congrArg Expr.smartNeg derivative_1113_11).trans (by with_unfolding_all rfl)

theorem derivative_1115_11 : e1115.diff ⟨11, by decide⟩ = e13333 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1114_11) (congrArg (Expr.smartMul e1114) derivative_260_11)).trans (by with_unfolding_all rfl)

theorem derivative_1116_11 : e1116.diff ⟨11, by decide⟩ = e13334 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1115_11) (congrArg (Expr.smartMul e1115) derivative_158_11)).trans (by with_unfolding_all rfl)

theorem derivative_1117_11 : e1117.diff ⟨11, by decide⟩ = e13335 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1111_11) (congrArg (Expr.smartMul e1111) derivative_143_11)).trans (by with_unfolding_all rfl)

theorem derivative_1118_11 : e1118.diff ⟨11, by decide⟩ = e13336 := (congrArg₂ Expr.smartAdd derivative_1116_11 derivative_1117_11).trans (by with_unfolding_all rfl)

theorem derivative_1119_11 : e1119.diff ⟨11, by decide⟩ = e13339 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1118_11) (congrArg (Expr.smartMul e1118) derivative_172_11)).trans (by with_unfolding_all rfl)

theorem derivative_1120_11 : e1120.diff ⟨11, by decide⟩ = e13340 := (congrArg₂ Expr.smartAdd derivative_1110_11 derivative_1119_11).trans (by with_unfolding_all rfl)

theorem derivative_1121_11 : e1121.diff ⟨11, by decide⟩ = e13343 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1120_11) (congrArg (Expr.smartMul e1120) derivative_253_11)).trans (by with_unfolding_all rfl)

theorem derivative_1122_11 : e1122.diff ⟨11, by decide⟩ = e13346 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1121_11) (congrArg (Expr.smartMul e1121) derivative_179_11)).trans (by with_unfolding_all rfl)

theorem derivative_1123_11 : e1123.diff ⟨11, by decide⟩ = e13349 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1115_11) (congrArg (Expr.smartMul e1115) derivative_154_11)).trans (by with_unfolding_all rfl)

theorem derivative_1124_11 : e1124.diff ⟨11, by decide⟩ = e13352 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1105_11) (congrArg (Expr.smartMul e1105) derivative_165_11)).trans (by with_unfolding_all rfl)

theorem derivative_1125_11 : e1125.diff ⟨11, by decide⟩ = e13353 := (congrArg₂ Expr.smartAdd derivative_1123_11 derivative_1124_11).trans (by with_unfolding_all rfl)

theorem derivative_1126_11 : e1126.diff ⟨11, by decide⟩ = e13356 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1125_11) (congrArg (Expr.smartMul e1125) derivative_181_11)).trans (by with_unfolding_all rfl)

theorem derivative_1127_11 : e1127.diff ⟨11, by decide⟩ = e13357 := (congrArg₂ Expr.smartAdd derivative_1122_11 derivative_1126_11).trans (by with_unfolding_all rfl)

theorem derivative_1128_11 : e1128.diff ⟨11, by decide⟩ = e13360 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1127_11) (congrArg (Expr.smartMul e1127) derivative_186_11)).trans (by with_unfolding_all rfl)

theorem derivative_1129_11 : e1129.diff ⟨11, by decide⟩ = e13361 := (congrArg₂ Expr.smartAdd derivative_1108_11 derivative_1128_11).trans (by with_unfolding_all rfl)

theorem derivative_1130_11 : e1130.diff ⟨11, by decide⟩ = e13364 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1118_11) (congrArg (Expr.smartMul e1118) derivative_263_11)).trans (by with_unfolding_all rfl)

theorem derivative_1131_11 : e1131.diff ⟨11, by decide⟩ = e13367 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1130_11) (congrArg (Expr.smartMul e1130) derivative_176_11)).trans (by with_unfolding_all rfl)

theorem derivative_1132_11 : e1132.diff ⟨11, by decide⟩ = e13368 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1111_11) (congrArg (Expr.smartMul e1111) derivative_158_11)).trans (by with_unfolding_all rfl)

theorem derivative_1133_11 : e1133.diff ⟨11, by decide⟩ = e13369 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1115_11) (congrArg (Expr.smartMul e1115) derivative_143_11)).trans (by with_unfolding_all rfl)

theorem derivative_1134_11 : e1134.diff ⟨11, by decide⟩ = e13370 := (congrArg Expr.smartNeg derivative_1133_11).trans (by with_unfolding_all rfl)

theorem derivative_1135_11 : e1135.diff ⟨11, by decide⟩ = e13371 := (congrArg₂ Expr.smartAdd derivative_1132_11 derivative_1134_11).trans (by with_unfolding_all rfl)

theorem derivative_1136_11 : e1136.diff ⟨11, by decide⟩ = e13374 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1135_11) (congrArg (Expr.smartMul e1135) derivative_177_11)).trans (by with_unfolding_all rfl)

theorem derivative_1137_11 : e1137.diff ⟨11, by decide⟩ = e13375 := (congrArg₂ Expr.smartAdd derivative_1131_11 derivative_1136_11).trans (by with_unfolding_all rfl)

theorem derivative_1138_11 : e1138.diff ⟨11, by decide⟩ = e13376 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1137_11) (congrArg (Expr.smartMul e1137) derivative_188_11)).trans (by with_unfolding_all rfl)

theorem derivative_1139_11 : e1139.diff ⟨11, by decide⟩ = e13377 := (congrArg₂ Expr.smartAdd derivative_1129_11 derivative_1138_11).trans (by with_unfolding_all rfl)

theorem derivative_1104_12 : e1104.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_12 derivative_149_12).trans (by with_unfolding_all rfl)

theorem derivative_1105_12 : e1105.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1104_12) (congrArg (Expr.smartMul e1104) derivative_245_12)).trans (by with_unfolding_all rfl)

theorem derivative_1106_12 : e1106.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1105_12) (congrArg (Expr.smartMul e1105) derivative_243_12)).trans (by with_unfolding_all rfl)

theorem derivative_1107_12 : e1107.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1106_12) (congrArg (Expr.smartMul e1106) derivative_183_12)).trans (by with_unfolding_all rfl)

theorem derivative_1108_12 : e1108.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1107_12) (congrArg (Expr.smartMul e1107) derivative_182_12)).trans (by with_unfolding_all rfl)

theorem derivative_1109_12 : e1109.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1105_12) (congrArg (Expr.smartMul e1105) derivative_158_12)).trans (by with_unfolding_all rfl)

theorem derivative_1110_12 : e1110.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1109_12) (congrArg (Expr.smartMul e1109) derivative_168_12)).trans (by with_unfolding_all rfl)

theorem derivative_1111_12 : e1111.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1105_12) (congrArg (Expr.smartMul e1105) derivative_143_12)).trans (by with_unfolding_all rfl)

theorem derivative_1112_12 : e1112.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1111_12) (congrArg (Expr.smartMul e1111) derivative_161_12)).trans (by with_unfolding_all rfl)

theorem derivative_1113_12 : e1113.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1112_12 derivative_1112_12).trans (by with_unfolding_all rfl)

theorem derivative_1114_12 : e1114.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1113_12).trans (by with_unfolding_all rfl)

theorem derivative_1115_12 : e1115.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1114_12) (congrArg (Expr.smartMul e1114) derivative_260_12)).trans (by with_unfolding_all rfl)

theorem derivative_1116_12 : e1116.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1115_12) (congrArg (Expr.smartMul e1115) derivative_158_12)).trans (by with_unfolding_all rfl)

theorem derivative_1117_12 : e1117.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1111_12) (congrArg (Expr.smartMul e1111) derivative_143_12)).trans (by with_unfolding_all rfl)

theorem derivative_1118_12 : e1118.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1116_12 derivative_1117_12).trans (by with_unfolding_all rfl)

theorem derivative_1119_12 : e1119.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1118_12) (congrArg (Expr.smartMul e1118) derivative_172_12)).trans (by with_unfolding_all rfl)

theorem derivative_1120_12 : e1120.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1110_12 derivative_1119_12).trans (by with_unfolding_all rfl)

theorem derivative_1121_12 : e1121.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1120_12) (congrArg (Expr.smartMul e1120) derivative_253_12)).trans (by with_unfolding_all rfl)

theorem derivative_1122_12 : e1122.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1121_12) (congrArg (Expr.smartMul e1121) derivative_179_12)).trans (by with_unfolding_all rfl)

theorem derivative_1123_12 : e1123.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1115_12) (congrArg (Expr.smartMul e1115) derivative_154_12)).trans (by with_unfolding_all rfl)

theorem derivative_1124_12 : e1124.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1105_12) (congrArg (Expr.smartMul e1105) derivative_165_12)).trans (by with_unfolding_all rfl)

theorem derivative_1125_12 : e1125.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1123_12 derivative_1124_12).trans (by with_unfolding_all rfl)

theorem derivative_1126_12 : e1126.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1125_12) (congrArg (Expr.smartMul e1125) derivative_181_12)).trans (by with_unfolding_all rfl)

theorem derivative_1127_12 : e1127.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1122_12 derivative_1126_12).trans (by with_unfolding_all rfl)

theorem derivative_1128_12 : e1128.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1127_12) (congrArg (Expr.smartMul e1127) derivative_186_12)).trans (by with_unfolding_all rfl)

theorem derivative_1129_12 : e1129.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1108_12 derivative_1128_12).trans (by with_unfolding_all rfl)

theorem derivative_1130_12 : e1130.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1118_12) (congrArg (Expr.smartMul e1118) derivative_263_12)).trans (by with_unfolding_all rfl)

theorem derivative_1131_12 : e1131.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1130_12) (congrArg (Expr.smartMul e1130) derivative_176_12)).trans (by with_unfolding_all rfl)

theorem derivative_1132_12 : e1132.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1111_12) (congrArg (Expr.smartMul e1111) derivative_158_12)).trans (by with_unfolding_all rfl)

theorem derivative_1133_12 : e1133.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1115_12) (congrArg (Expr.smartMul e1115) derivative_143_12)).trans (by with_unfolding_all rfl)

theorem derivative_1134_12 : e1134.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1133_12).trans (by with_unfolding_all rfl)

theorem derivative_1135_12 : e1135.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1132_12 derivative_1134_12).trans (by with_unfolding_all rfl)

theorem derivative_1136_12 : e1136.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1135_12) (congrArg (Expr.smartMul e1135) derivative_177_12)).trans (by with_unfolding_all rfl)

theorem derivative_1137_12 : e1137.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1131_12 derivative_1136_12).trans (by with_unfolding_all rfl)

theorem derivative_1138_12 : e1138.diff ⟨12, by decide⟩ = e1137 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1137_12) (congrArg (Expr.smartMul e1137) derivative_188_12)).trans (by with_unfolding_all rfl)

theorem derivative_1139_12 : e1139.diff ⟨12, by decide⟩ = e1137 := (congrArg₂ Expr.smartAdd derivative_1129_12 derivative_1138_12).trans (by with_unfolding_all rfl)

theorem derivative_1104_13 : e1104.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_13 derivative_149_13).trans (by with_unfolding_all rfl)

theorem derivative_1105_13 : e1105.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1104_13) (congrArg (Expr.smartMul e1104) derivative_245_13)).trans (by with_unfolding_all rfl)

theorem derivative_1106_13 : e1106.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1105_13) (congrArg (Expr.smartMul e1105) derivative_243_13)).trans (by with_unfolding_all rfl)

theorem derivative_1107_13 : e1107.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1106_13) (congrArg (Expr.smartMul e1106) derivative_183_13)).trans (by with_unfolding_all rfl)

theorem derivative_1108_13 : e1108.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1107_13) (congrArg (Expr.smartMul e1107) derivative_182_13)).trans (by with_unfolding_all rfl)

theorem derivative_1109_13 : e1109.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1105_13) (congrArg (Expr.smartMul e1105) derivative_158_13)).trans (by with_unfolding_all rfl)

theorem derivative_1110_13 : e1110.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1109_13) (congrArg (Expr.smartMul e1109) derivative_168_13)).trans (by with_unfolding_all rfl)

theorem derivative_1111_13 : e1111.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1105_13) (congrArg (Expr.smartMul e1105) derivative_143_13)).trans (by with_unfolding_all rfl)

theorem derivative_1112_13 : e1112.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1111_13) (congrArg (Expr.smartMul e1111) derivative_161_13)).trans (by with_unfolding_all rfl)

theorem derivative_1113_13 : e1113.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1112_13 derivative_1112_13).trans (by with_unfolding_all rfl)

theorem derivative_1114_13 : e1114.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1113_13).trans (by with_unfolding_all rfl)

theorem derivative_1115_13 : e1115.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1114_13) (congrArg (Expr.smartMul e1114) derivative_260_13)).trans (by with_unfolding_all rfl)

theorem derivative_1116_13 : e1116.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1115_13) (congrArg (Expr.smartMul e1115) derivative_158_13)).trans (by with_unfolding_all rfl)

theorem derivative_1117_13 : e1117.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1111_13) (congrArg (Expr.smartMul e1111) derivative_143_13)).trans (by with_unfolding_all rfl)

theorem derivative_1118_13 : e1118.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1116_13 derivative_1117_13).trans (by with_unfolding_all rfl)

theorem derivative_1119_13 : e1119.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1118_13) (congrArg (Expr.smartMul e1118) derivative_172_13)).trans (by with_unfolding_all rfl)

theorem derivative_1120_13 : e1120.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1110_13 derivative_1119_13).trans (by with_unfolding_all rfl)

theorem derivative_1121_13 : e1121.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1120_13) (congrArg (Expr.smartMul e1120) derivative_253_13)).trans (by with_unfolding_all rfl)

theorem derivative_1122_13 : e1122.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1121_13) (congrArg (Expr.smartMul e1121) derivative_179_13)).trans (by with_unfolding_all rfl)

theorem derivative_1123_13 : e1123.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1115_13) (congrArg (Expr.smartMul e1115) derivative_154_13)).trans (by with_unfolding_all rfl)

theorem derivative_1124_13 : e1124.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1105_13) (congrArg (Expr.smartMul e1105) derivative_165_13)).trans (by with_unfolding_all rfl)

theorem derivative_1125_13 : e1125.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1123_13 derivative_1124_13).trans (by with_unfolding_all rfl)

theorem derivative_1126_13 : e1126.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1125_13) (congrArg (Expr.smartMul e1125) derivative_181_13)).trans (by with_unfolding_all rfl)

theorem derivative_1127_13 : e1127.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1122_13 derivative_1126_13).trans (by with_unfolding_all rfl)

theorem derivative_1128_13 : e1128.diff ⟨13, by decide⟩ = e13378 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1127_13) (congrArg (Expr.smartMul e1127) derivative_186_13)).trans (by with_unfolding_all rfl)

theorem derivative_1129_13 : e1129.diff ⟨13, by decide⟩ = e13378 := (congrArg₂ Expr.smartAdd derivative_1108_13 derivative_1128_13).trans (by with_unfolding_all rfl)

theorem derivative_1130_13 : e1130.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1118_13) (congrArg (Expr.smartMul e1118) derivative_263_13)).trans (by with_unfolding_all rfl)

theorem derivative_1131_13 : e1131.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1130_13) (congrArg (Expr.smartMul e1130) derivative_176_13)).trans (by with_unfolding_all rfl)

theorem derivative_1132_13 : e1132.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1111_13) (congrArg (Expr.smartMul e1111) derivative_158_13)).trans (by with_unfolding_all rfl)

theorem derivative_1133_13 : e1133.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1115_13) (congrArg (Expr.smartMul e1115) derivative_143_13)).trans (by with_unfolding_all rfl)

theorem derivative_1134_13 : e1134.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1133_13).trans (by with_unfolding_all rfl)

theorem derivative_1135_13 : e1135.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1132_13 derivative_1134_13).trans (by with_unfolding_all rfl)

theorem derivative_1136_13 : e1136.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1135_13) (congrArg (Expr.smartMul e1135) derivative_177_13)).trans (by with_unfolding_all rfl)

theorem derivative_1137_13 : e1137.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1131_13 derivative_1136_13).trans (by with_unfolding_all rfl)

theorem derivative_1138_13 : e1138.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1137_13) (congrArg (Expr.smartMul e1137) derivative_188_13)).trans (by with_unfolding_all rfl)

theorem derivative_1139_13 : e1139.diff ⟨13, by decide⟩ = e13378 := (congrArg₂ Expr.smartAdd derivative_1129_13 derivative_1138_13).trans (by with_unfolding_all rfl)

theorem derivative_1104_14 : e1104.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_14 derivative_149_14).trans (by with_unfolding_all rfl)

theorem derivative_1105_14 : e1105.diff ⟨14, by decide⟩ = e13379 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1104_14) (congrArg (Expr.smartMul e1104) derivative_245_14)).trans (by with_unfolding_all rfl)

theorem derivative_1106_14 : e1106.diff ⟨14, by decide⟩ = e13382 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1105_14) (congrArg (Expr.smartMul e1105) derivative_243_14)).trans (by with_unfolding_all rfl)

theorem derivative_1107_14 : e1107.diff ⟨14, by decide⟩ = e13385 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1106_14) (congrArg (Expr.smartMul e1106) derivative_183_14)).trans (by with_unfolding_all rfl)

theorem derivative_1108_14 : e1108.diff ⟨14, by decide⟩ = e13388 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1107_14) (congrArg (Expr.smartMul e1107) derivative_182_14)).trans (by with_unfolding_all rfl)

theorem derivative_1109_14 : e1109.diff ⟨14, by decide⟩ = e13389 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1105_14) (congrArg (Expr.smartMul e1105) derivative_158_14)).trans (by with_unfolding_all rfl)

theorem derivative_1110_14 : e1110.diff ⟨14, by decide⟩ = e13392 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1109_14) (congrArg (Expr.smartMul e1109) derivative_168_14)).trans (by with_unfolding_all rfl)

theorem derivative_1111_14 : e1111.diff ⟨14, by decide⟩ = e13393 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1105_14) (congrArg (Expr.smartMul e1105) derivative_143_14)).trans (by with_unfolding_all rfl)

theorem derivative_1112_14 : e1112.diff ⟨14, by decide⟩ = e13396 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1111_14) (congrArg (Expr.smartMul e1111) derivative_161_14)).trans (by with_unfolding_all rfl)

theorem derivative_1113_14 : e1113.diff ⟨14, by decide⟩ = e13397 := (congrArg₂ Expr.smartAdd derivative_1112_14 derivative_1112_14).trans (by with_unfolding_all rfl)

theorem derivative_1114_14 : e1114.diff ⟨14, by decide⟩ = e13398 := (congrArg Expr.smartNeg derivative_1113_14).trans (by with_unfolding_all rfl)

theorem derivative_1115_14 : e1115.diff ⟨14, by decide⟩ = e13401 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1114_14) (congrArg (Expr.smartMul e1114) derivative_260_14)).trans (by with_unfolding_all rfl)

theorem derivative_1116_14 : e1116.diff ⟨14, by decide⟩ = e13402 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1115_14) (congrArg (Expr.smartMul e1115) derivative_158_14)).trans (by with_unfolding_all rfl)

theorem derivative_1117_14 : e1117.diff ⟨14, by decide⟩ = e13403 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1111_14) (congrArg (Expr.smartMul e1111) derivative_143_14)).trans (by with_unfolding_all rfl)

theorem derivative_1118_14 : e1118.diff ⟨14, by decide⟩ = e13404 := (congrArg₂ Expr.smartAdd derivative_1116_14 derivative_1117_14).trans (by with_unfolding_all rfl)

theorem derivative_1119_14 : e1119.diff ⟨14, by decide⟩ = e13407 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1118_14) (congrArg (Expr.smartMul e1118) derivative_172_14)).trans (by with_unfolding_all rfl)

theorem derivative_1120_14 : e1120.diff ⟨14, by decide⟩ = e13408 := (congrArg₂ Expr.smartAdd derivative_1110_14 derivative_1119_14).trans (by with_unfolding_all rfl)

theorem derivative_1121_14 : e1121.diff ⟨14, by decide⟩ = e13411 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1120_14) (congrArg (Expr.smartMul e1120) derivative_253_14)).trans (by with_unfolding_all rfl)

theorem derivative_1122_14 : e1122.diff ⟨14, by decide⟩ = e13414 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1121_14) (congrArg (Expr.smartMul e1121) derivative_179_14)).trans (by with_unfolding_all rfl)

theorem derivative_1123_14 : e1123.diff ⟨14, by decide⟩ = e13417 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1115_14) (congrArg (Expr.smartMul e1115) derivative_154_14)).trans (by with_unfolding_all rfl)

theorem derivative_1124_14 : e1124.diff ⟨14, by decide⟩ = e13420 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1105_14) (congrArg (Expr.smartMul e1105) derivative_165_14)).trans (by with_unfolding_all rfl)

theorem derivative_1125_14 : e1125.diff ⟨14, by decide⟩ = e13421 := (congrArg₂ Expr.smartAdd derivative_1123_14 derivative_1124_14).trans (by with_unfolding_all rfl)

theorem derivative_1126_14 : e1126.diff ⟨14, by decide⟩ = e13424 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1125_14) (congrArg (Expr.smartMul e1125) derivative_181_14)).trans (by with_unfolding_all rfl)

theorem derivative_1127_14 : e1127.diff ⟨14, by decide⟩ = e13425 := (congrArg₂ Expr.smartAdd derivative_1122_14 derivative_1126_14).trans (by with_unfolding_all rfl)

theorem derivative_1128_14 : e1128.diff ⟨14, by decide⟩ = e13428 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1127_14) (congrArg (Expr.smartMul e1127) derivative_186_14)).trans (by with_unfolding_all rfl)

theorem derivative_1129_14 : e1129.diff ⟨14, by decide⟩ = e13429 := (congrArg₂ Expr.smartAdd derivative_1108_14 derivative_1128_14).trans (by with_unfolding_all rfl)

theorem derivative_1130_14 : e1130.diff ⟨14, by decide⟩ = e13432 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1118_14) (congrArg (Expr.smartMul e1118) derivative_263_14)).trans (by with_unfolding_all rfl)

theorem derivative_1131_14 : e1131.diff ⟨14, by decide⟩ = e13435 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1130_14) (congrArg (Expr.smartMul e1130) derivative_176_14)).trans (by with_unfolding_all rfl)

theorem derivative_1132_14 : e1132.diff ⟨14, by decide⟩ = e13436 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1111_14) (congrArg (Expr.smartMul e1111) derivative_158_14)).trans (by with_unfolding_all rfl)

theorem derivative_1133_14 : e1133.diff ⟨14, by decide⟩ = e13437 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1115_14) (congrArg (Expr.smartMul e1115) derivative_143_14)).trans (by with_unfolding_all rfl)

theorem derivative_1134_14 : e1134.diff ⟨14, by decide⟩ = e13438 := (congrArg Expr.smartNeg derivative_1133_14).trans (by with_unfolding_all rfl)

theorem derivative_1135_14 : e1135.diff ⟨14, by decide⟩ = e13439 := (congrArg₂ Expr.smartAdd derivative_1132_14 derivative_1134_14).trans (by with_unfolding_all rfl)

theorem derivative_1136_14 : e1136.diff ⟨14, by decide⟩ = e13442 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1135_14) (congrArg (Expr.smartMul e1135) derivative_177_14)).trans (by with_unfolding_all rfl)

theorem derivative_1137_14 : e1137.diff ⟨14, by decide⟩ = e13443 := (congrArg₂ Expr.smartAdd derivative_1131_14 derivative_1136_14).trans (by with_unfolding_all rfl)

theorem derivative_1138_14 : e1138.diff ⟨14, by decide⟩ = e13444 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1137_14) (congrArg (Expr.smartMul e1137) derivative_188_14)).trans (by with_unfolding_all rfl)

theorem derivative_1139_14 : e1139.diff ⟨14, by decide⟩ = e13445 := (congrArg₂ Expr.smartAdd derivative_1129_14 derivative_1138_14).trans (by with_unfolding_all rfl)

theorem derivative_1104_15 : e1104.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_15 derivative_149_15).trans (by with_unfolding_all rfl)

theorem derivative_1105_15 : e1105.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1104_15) (congrArg (Expr.smartMul e1104) derivative_245_15)).trans (by with_unfolding_all rfl)

theorem derivative_1106_15 : e1106.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1105_15) (congrArg (Expr.smartMul e1105) derivative_243_15)).trans (by with_unfolding_all rfl)

theorem derivative_1107_15 : e1107.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1106_15) (congrArg (Expr.smartMul e1106) derivative_183_15)).trans (by with_unfolding_all rfl)

theorem derivative_1108_15 : e1108.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1107_15) (congrArg (Expr.smartMul e1107) derivative_182_15)).trans (by with_unfolding_all rfl)

theorem derivative_1109_15 : e1109.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1105_15) (congrArg (Expr.smartMul e1105) derivative_158_15)).trans (by with_unfolding_all rfl)

theorem derivative_1110_15 : e1110.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1109_15) (congrArg (Expr.smartMul e1109) derivative_168_15)).trans (by with_unfolding_all rfl)

theorem derivative_1111_15 : e1111.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1105_15) (congrArg (Expr.smartMul e1105) derivative_143_15)).trans (by with_unfolding_all rfl)

theorem derivative_1112_15 : e1112.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1111_15) (congrArg (Expr.smartMul e1111) derivative_161_15)).trans (by with_unfolding_all rfl)

theorem derivative_1113_15 : e1113.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1112_15 derivative_1112_15).trans (by with_unfolding_all rfl)

theorem derivative_1114_15 : e1114.diff ⟨15, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1113_15).trans (by with_unfolding_all rfl)

theorem derivative_1115_15 : e1115.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1114_15) (congrArg (Expr.smartMul e1114) derivative_260_15)).trans (by with_unfolding_all rfl)

theorem derivative_1116_15 : e1116.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1115_15) (congrArg (Expr.smartMul e1115) derivative_158_15)).trans (by with_unfolding_all rfl)

theorem derivative_1117_15 : e1117.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1111_15) (congrArg (Expr.smartMul e1111) derivative_143_15)).trans (by with_unfolding_all rfl)

theorem derivative_1118_15 : e1118.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1116_15 derivative_1117_15).trans (by with_unfolding_all rfl)

theorem derivative_1119_15 : e1119.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1118_15) (congrArg (Expr.smartMul e1118) derivative_172_15)).trans (by with_unfolding_all rfl)

theorem derivative_1120_15 : e1120.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1110_15 derivative_1119_15).trans (by with_unfolding_all rfl)

theorem derivative_1121_15 : e1121.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1120_15) (congrArg (Expr.smartMul e1120) derivative_253_15)).trans (by with_unfolding_all rfl)

theorem derivative_1122_15 : e1122.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1121_15) (congrArg (Expr.smartMul e1121) derivative_179_15)).trans (by with_unfolding_all rfl)

theorem derivative_1123_15 : e1123.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1115_15) (congrArg (Expr.smartMul e1115) derivative_154_15)).trans (by with_unfolding_all rfl)

theorem derivative_1124_15 : e1124.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1105_15) (congrArg (Expr.smartMul e1105) derivative_165_15)).trans (by with_unfolding_all rfl)

theorem derivative_1125_15 : e1125.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1123_15 derivative_1124_15).trans (by with_unfolding_all rfl)

theorem derivative_1126_15 : e1126.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1125_15) (congrArg (Expr.smartMul e1125) derivative_181_15)).trans (by with_unfolding_all rfl)

theorem derivative_1127_15 : e1127.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1122_15 derivative_1126_15).trans (by with_unfolding_all rfl)

theorem derivative_1128_15 : e1128.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1127_15) (congrArg (Expr.smartMul e1127) derivative_186_15)).trans (by with_unfolding_all rfl)

theorem derivative_1129_15 : e1129.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1108_15 derivative_1128_15).trans (by with_unfolding_all rfl)

theorem derivative_1130_15 : e1130.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1118_15) (congrArg (Expr.smartMul e1118) derivative_263_15)).trans (by with_unfolding_all rfl)

theorem derivative_1131_15 : e1131.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1130_15) (congrArg (Expr.smartMul e1130) derivative_176_15)).trans (by with_unfolding_all rfl)

theorem derivative_1132_15 : e1132.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1111_15) (congrArg (Expr.smartMul e1111) derivative_158_15)).trans (by with_unfolding_all rfl)

theorem derivative_1133_15 : e1133.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1115_15) (congrArg (Expr.smartMul e1115) derivative_143_15)).trans (by with_unfolding_all rfl)

theorem derivative_1134_15 : e1134.diff ⟨15, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1133_15).trans (by with_unfolding_all rfl)

theorem derivative_1135_15 : e1135.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1132_15 derivative_1134_15).trans (by with_unfolding_all rfl)

theorem derivative_1136_15 : e1136.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1135_15) (congrArg (Expr.smartMul e1135) derivative_177_15)).trans (by with_unfolding_all rfl)

theorem derivative_1137_15 : e1137.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1131_15 derivative_1136_15).trans (by with_unfolding_all rfl)

theorem derivative_1138_15 : e1138.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1137_15) (congrArg (Expr.smartMul e1137) derivative_188_15)).trans (by with_unfolding_all rfl)

theorem derivative_1139_15 : e1139.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1129_15 derivative_1138_15).trans (by with_unfolding_all rfl)

theorem derivative_1104_16 : e1104.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_16 derivative_149_16).trans (by with_unfolding_all rfl)

theorem derivative_1105_16 : e1105.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1104_16) (congrArg (Expr.smartMul e1104) derivative_245_16)).trans (by with_unfolding_all rfl)

theorem derivative_1106_16 : e1106.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1105_16) (congrArg (Expr.smartMul e1105) derivative_243_16)).trans (by with_unfolding_all rfl)

theorem derivative_1107_16 : e1107.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1106_16) (congrArg (Expr.smartMul e1106) derivative_183_16)).trans (by with_unfolding_all rfl)

theorem derivative_1108_16 : e1108.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1107_16) (congrArg (Expr.smartMul e1107) derivative_182_16)).trans (by with_unfolding_all rfl)

theorem derivative_1109_16 : e1109.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1105_16) (congrArg (Expr.smartMul e1105) derivative_158_16)).trans (by with_unfolding_all rfl)

theorem derivative_1110_16 : e1110.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1109_16) (congrArg (Expr.smartMul e1109) derivative_168_16)).trans (by with_unfolding_all rfl)

theorem derivative_1111_16 : e1111.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1105_16) (congrArg (Expr.smartMul e1105) derivative_143_16)).trans (by with_unfolding_all rfl)

theorem derivative_1112_16 : e1112.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1111_16) (congrArg (Expr.smartMul e1111) derivative_161_16)).trans (by with_unfolding_all rfl)

theorem derivative_1113_16 : e1113.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1112_16 derivative_1112_16).trans (by with_unfolding_all rfl)

theorem derivative_1114_16 : e1114.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1113_16).trans (by with_unfolding_all rfl)

theorem derivative_1115_16 : e1115.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1114_16) (congrArg (Expr.smartMul e1114) derivative_260_16)).trans (by with_unfolding_all rfl)

theorem derivative_1116_16 : e1116.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1115_16) (congrArg (Expr.smartMul e1115) derivative_158_16)).trans (by with_unfolding_all rfl)

theorem derivative_1117_16 : e1117.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1111_16) (congrArg (Expr.smartMul e1111) derivative_143_16)).trans (by with_unfolding_all rfl)

theorem derivative_1118_16 : e1118.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1116_16 derivative_1117_16).trans (by with_unfolding_all rfl)

theorem derivative_1119_16 : e1119.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1118_16) (congrArg (Expr.smartMul e1118) derivative_172_16)).trans (by with_unfolding_all rfl)

theorem derivative_1120_16 : e1120.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1110_16 derivative_1119_16).trans (by with_unfolding_all rfl)

theorem derivative_1121_16 : e1121.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1120_16) (congrArg (Expr.smartMul e1120) derivative_253_16)).trans (by with_unfolding_all rfl)

theorem derivative_1122_16 : e1122.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1121_16) (congrArg (Expr.smartMul e1121) derivative_179_16)).trans (by with_unfolding_all rfl)

theorem derivative_1123_16 : e1123.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1115_16) (congrArg (Expr.smartMul e1115) derivative_154_16)).trans (by with_unfolding_all rfl)

theorem derivative_1124_16 : e1124.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1105_16) (congrArg (Expr.smartMul e1105) derivative_165_16)).trans (by with_unfolding_all rfl)

theorem derivative_1125_16 : e1125.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1123_16 derivative_1124_16).trans (by with_unfolding_all rfl)

theorem derivative_1126_16 : e1126.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1125_16) (congrArg (Expr.smartMul e1125) derivative_181_16)).trans (by with_unfolding_all rfl)

theorem derivative_1127_16 : e1127.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1122_16 derivative_1126_16).trans (by with_unfolding_all rfl)

theorem derivative_1128_16 : e1128.diff ⟨16, by decide⟩ = e13446 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1127_16) (congrArg (Expr.smartMul e1127) derivative_186_16)).trans (by with_unfolding_all rfl)

theorem derivative_1129_16 : e1129.diff ⟨16, by decide⟩ = e13446 := (congrArg₂ Expr.smartAdd derivative_1108_16 derivative_1128_16).trans (by with_unfolding_all rfl)

theorem derivative_1130_16 : e1130.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1118_16) (congrArg (Expr.smartMul e1118) derivative_263_16)).trans (by with_unfolding_all rfl)

theorem derivative_1131_16 : e1131.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1130_16) (congrArg (Expr.smartMul e1130) derivative_176_16)).trans (by with_unfolding_all rfl)

theorem derivative_1132_16 : e1132.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1111_16) (congrArg (Expr.smartMul e1111) derivative_158_16)).trans (by with_unfolding_all rfl)

theorem derivative_1133_16 : e1133.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1115_16) (congrArg (Expr.smartMul e1115) derivative_143_16)).trans (by with_unfolding_all rfl)

theorem derivative_1134_16 : e1134.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1133_16).trans (by with_unfolding_all rfl)

theorem derivative_1135_16 : e1135.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1132_16 derivative_1134_16).trans (by with_unfolding_all rfl)

theorem derivative_1136_16 : e1136.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1135_16) (congrArg (Expr.smartMul e1135) derivative_177_16)).trans (by with_unfolding_all rfl)

theorem derivative_1137_16 : e1137.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1131_16 derivative_1136_16).trans (by with_unfolding_all rfl)

theorem derivative_1138_16 : e1138.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1137_16) (congrArg (Expr.smartMul e1137) derivative_188_16)).trans (by with_unfolding_all rfl)

theorem derivative_1139_16 : e1139.diff ⟨16, by decide⟩ = e13446 := (congrArg₂ Expr.smartAdd derivative_1129_16 derivative_1138_16).trans (by with_unfolding_all rfl)

theorem derivative_1104_17 : e1104.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_17 derivative_149_17).trans (by with_unfolding_all rfl)

theorem derivative_1105_17 : e1105.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1104_17) (congrArg (Expr.smartMul e1104) derivative_245_17)).trans (by with_unfolding_all rfl)

theorem derivative_1106_17 : e1106.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1105_17) (congrArg (Expr.smartMul e1105) derivative_243_17)).trans (by with_unfolding_all rfl)

theorem derivative_1107_17 : e1107.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1106_17) (congrArg (Expr.smartMul e1106) derivative_183_17)).trans (by with_unfolding_all rfl)

theorem derivative_1108_17 : e1108.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1107_17) (congrArg (Expr.smartMul e1107) derivative_182_17)).trans (by with_unfolding_all rfl)

theorem derivative_1109_17 : e1109.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1105_17) (congrArg (Expr.smartMul e1105) derivative_158_17)).trans (by with_unfolding_all rfl)

theorem derivative_1110_17 : e1110.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1109_17) (congrArg (Expr.smartMul e1109) derivative_168_17)).trans (by with_unfolding_all rfl)

theorem derivative_1111_17 : e1111.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1105_17) (congrArg (Expr.smartMul e1105) derivative_143_17)).trans (by with_unfolding_all rfl)

theorem derivative_1112_17 : e1112.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1111_17) (congrArg (Expr.smartMul e1111) derivative_161_17)).trans (by with_unfolding_all rfl)

theorem derivative_1113_17 : e1113.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1112_17 derivative_1112_17).trans (by with_unfolding_all rfl)

theorem derivative_1114_17 : e1114.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1113_17).trans (by with_unfolding_all rfl)

theorem derivative_1115_17 : e1115.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1114_17) (congrArg (Expr.smartMul e1114) derivative_260_17)).trans (by with_unfolding_all rfl)

theorem derivative_1116_17 : e1116.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1115_17) (congrArg (Expr.smartMul e1115) derivative_158_17)).trans (by with_unfolding_all rfl)

theorem derivative_1117_17 : e1117.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1111_17) (congrArg (Expr.smartMul e1111) derivative_143_17)).trans (by with_unfolding_all rfl)

theorem derivative_1118_17 : e1118.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1116_17 derivative_1117_17).trans (by with_unfolding_all rfl)

theorem derivative_1119_17 : e1119.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1118_17) (congrArg (Expr.smartMul e1118) derivative_172_17)).trans (by with_unfolding_all rfl)

theorem derivative_1120_17 : e1120.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1110_17 derivative_1119_17).trans (by with_unfolding_all rfl)

theorem derivative_1121_17 : e1121.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1120_17) (congrArg (Expr.smartMul e1120) derivative_253_17)).trans (by with_unfolding_all rfl)

theorem derivative_1122_17 : e1122.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1121_17) (congrArg (Expr.smartMul e1121) derivative_179_17)).trans (by with_unfolding_all rfl)

theorem derivative_1123_17 : e1123.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1115_17) (congrArg (Expr.smartMul e1115) derivative_154_17)).trans (by with_unfolding_all rfl)

theorem derivative_1124_17 : e1124.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1105_17) (congrArg (Expr.smartMul e1105) derivative_165_17)).trans (by with_unfolding_all rfl)

theorem derivative_1125_17 : e1125.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1123_17 derivative_1124_17).trans (by with_unfolding_all rfl)

theorem derivative_1126_17 : e1126.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1125_17) (congrArg (Expr.smartMul e1125) derivative_181_17)).trans (by with_unfolding_all rfl)

theorem derivative_1127_17 : e1127.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1122_17 derivative_1126_17).trans (by with_unfolding_all rfl)

theorem derivative_1128_17 : e1128.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1127_17) (congrArg (Expr.smartMul e1127) derivative_186_17)).trans (by with_unfolding_all rfl)

theorem derivative_1129_17 : e1129.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1108_17 derivative_1128_17).trans (by with_unfolding_all rfl)

theorem derivative_1130_17 : e1130.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1118_17) (congrArg (Expr.smartMul e1118) derivative_263_17)).trans (by with_unfolding_all rfl)

theorem derivative_1131_17 : e1131.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1130_17) (congrArg (Expr.smartMul e1130) derivative_176_17)).trans (by with_unfolding_all rfl)

theorem derivative_1132_17 : e1132.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1111_17) (congrArg (Expr.smartMul e1111) derivative_158_17)).trans (by with_unfolding_all rfl)

theorem derivative_1133_17 : e1133.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1115_17) (congrArg (Expr.smartMul e1115) derivative_143_17)).trans (by with_unfolding_all rfl)

theorem derivative_1134_17 : e1134.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1133_17).trans (by with_unfolding_all rfl)

theorem derivative_1135_17 : e1135.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1132_17 derivative_1134_17).trans (by with_unfolding_all rfl)

theorem derivative_1136_17 : e1136.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1135_17) (congrArg (Expr.smartMul e1135) derivative_177_17)).trans (by with_unfolding_all rfl)

theorem derivative_1137_17 : e1137.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1131_17 derivative_1136_17).trans (by with_unfolding_all rfl)

theorem derivative_1138_17 : e1138.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1137_17) (congrArg (Expr.smartMul e1137) derivative_188_17)).trans (by with_unfolding_all rfl)

theorem derivative_1139_17 : e1139.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1129_17 derivative_1138_17).trans (by with_unfolding_all rfl)

theorem derivative_1140_0 : e1140.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_0) (congrArg (Expr.smartMul e62) derivative_125_0)).trans (by with_unfolding_all rfl)

theorem derivative_1141_0 : e1141.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1140_0 derivative_121_0).trans (by with_unfolding_all rfl)

theorem derivative_1142_0 : e1142.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1141_0) (congrArg (Expr.smartMul e1141) derivative_182_0)).trans (by with_unfolding_all rfl)

theorem derivative_1140_1 : e1140.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_1) (congrArg (Expr.smartMul e62) derivative_125_1)).trans (by with_unfolding_all rfl)

theorem derivative_1141_1 : e1141.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1140_1 derivative_121_1).trans (by with_unfolding_all rfl)

theorem derivative_1142_1 : e1142.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1141_1) (congrArg (Expr.smartMul e1141) derivative_182_1)).trans (by with_unfolding_all rfl)

theorem derivative_1140_2 : e1140.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_2) (congrArg (Expr.smartMul e62) derivative_125_2)).trans (by with_unfolding_all rfl)

theorem derivative_1141_2 : e1141.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1140_2 derivative_121_2).trans (by with_unfolding_all rfl)

theorem derivative_1142_2 : e1142.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1141_2) (congrArg (Expr.smartMul e1141) derivative_182_2)).trans (by with_unfolding_all rfl)

theorem derivative_1140_3 : e1140.diff ⟨3, by decide⟩ = e13448 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_3) (congrArg (Expr.smartMul e62) derivative_125_3)).trans (by with_unfolding_all rfl)

theorem derivative_1141_3 : e1141.diff ⟨3, by decide⟩ = e13449 := (congrArg₂ Expr.smartAdd derivative_1140_3 derivative_121_3).trans (by with_unfolding_all rfl)

theorem derivative_1142_3 : e1142.diff ⟨3, by decide⟩ = e13452 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1141_3) (congrArg (Expr.smartMul e1141) derivative_182_3)).trans (by with_unfolding_all rfl)

theorem derivative_1140_4 : e1140.diff ⟨4, by decide⟩ = e13453 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_4) (congrArg (Expr.smartMul e62) derivative_125_4)).trans (by with_unfolding_all rfl)

theorem derivative_1141_4 : e1141.diff ⟨4, by decide⟩ = e13454 := (congrArg₂ Expr.smartAdd derivative_1140_4 derivative_121_4).trans (by with_unfolding_all rfl)

theorem derivative_1142_4 : e1142.diff ⟨4, by decide⟩ = e13457 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1141_4) (congrArg (Expr.smartMul e1141) derivative_182_4)).trans (by with_unfolding_all rfl)

theorem derivative_1140_5 : e1140.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_5) (congrArg (Expr.smartMul e62) derivative_125_5)).trans (by with_unfolding_all rfl)

theorem derivative_1141_5 : e1141.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1140_5 derivative_121_5).trans (by with_unfolding_all rfl)

theorem derivative_1142_5 : e1142.diff ⟨5, by decide⟩ = e13458 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1141_5) (congrArg (Expr.smartMul e1141) derivative_182_5)).trans (by with_unfolding_all rfl)

theorem derivative_1140_6 : e1140.diff ⟨6, by decide⟩ = e13460 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_6) (congrArg (Expr.smartMul e62) derivative_125_6)).trans (by with_unfolding_all rfl)

theorem derivative_1141_6 : e1141.diff ⟨6, by decide⟩ = e13461 := (congrArg₂ Expr.smartAdd derivative_1140_6 derivative_121_6).trans (by with_unfolding_all rfl)

theorem derivative_1142_6 : e1142.diff ⟨6, by decide⟩ = e13464 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1141_6) (congrArg (Expr.smartMul e1141) derivative_182_6)).trans (by with_unfolding_all rfl)

theorem derivative_1140_7 : e1140.diff ⟨7, by decide⟩ = e13465 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_7) (congrArg (Expr.smartMul e62) derivative_125_7)).trans (by with_unfolding_all rfl)

theorem derivative_1141_7 : e1141.diff ⟨7, by decide⟩ = e13466 := (congrArg₂ Expr.smartAdd derivative_1140_7 derivative_121_7).trans (by with_unfolding_all rfl)

theorem derivative_1142_7 : e1142.diff ⟨7, by decide⟩ = e13469 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1141_7) (congrArg (Expr.smartMul e1141) derivative_182_7)).trans (by with_unfolding_all rfl)

theorem derivative_1140_8 : e1140.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_8) (congrArg (Expr.smartMul e62) derivative_125_8)).trans (by with_unfolding_all rfl)

theorem derivative_1141_8 : e1141.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1140_8 derivative_121_8).trans (by with_unfolding_all rfl)

theorem derivative_1142_8 : e1142.diff ⟨8, by decide⟩ = e13470 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1141_8) (congrArg (Expr.smartMul e1141) derivative_182_8)).trans (by with_unfolding_all rfl)

theorem derivative_1140_9 : e1140.diff ⟨9, by decide⟩ = e13472 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_9) (congrArg (Expr.smartMul e62) derivative_125_9)).trans (by with_unfolding_all rfl)

theorem derivative_1141_9 : e1141.diff ⟨9, by decide⟩ = e13473 := (congrArg₂ Expr.smartAdd derivative_1140_9 derivative_121_9).trans (by with_unfolding_all rfl)

theorem derivative_1142_9 : e1142.diff ⟨9, by decide⟩ = e13476 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1141_9) (congrArg (Expr.smartMul e1141) derivative_182_9)).trans (by with_unfolding_all rfl)

theorem derivative_1140_10 : e1140.diff ⟨10, by decide⟩ = e13477 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_10) (congrArg (Expr.smartMul e62) derivative_125_10)).trans (by with_unfolding_all rfl)

theorem derivative_1141_10 : e1141.diff ⟨10, by decide⟩ = e13478 := (congrArg₂ Expr.smartAdd derivative_1140_10 derivative_121_10).trans (by with_unfolding_all rfl)

theorem derivative_1142_10 : e1142.diff ⟨10, by decide⟩ = e13481 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1141_10) (congrArg (Expr.smartMul e1141) derivative_182_10)).trans (by with_unfolding_all rfl)

theorem derivative_1140_11 : e1140.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_11) (congrArg (Expr.smartMul e62) derivative_125_11)).trans (by with_unfolding_all rfl)

theorem derivative_1141_11 : e1141.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1140_11 derivative_121_11).trans (by with_unfolding_all rfl)

theorem derivative_1142_11 : e1142.diff ⟨11, by decide⟩ = e13482 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1141_11) (congrArg (Expr.smartMul e1141) derivative_182_11)).trans (by with_unfolding_all rfl)

theorem derivative_1140_12 : e1140.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_12) (congrArg (Expr.smartMul e62) derivative_125_12)).trans (by with_unfolding_all rfl)

theorem derivative_1141_12 : e1141.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1140_12 derivative_121_12).trans (by with_unfolding_all rfl)

theorem derivative_1142_12 : e1142.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1141_12) (congrArg (Expr.smartMul e1141) derivative_182_12)).trans (by with_unfolding_all rfl)

theorem derivative_1140_13 : e1140.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_13) (congrArg (Expr.smartMul e62) derivative_125_13)).trans (by with_unfolding_all rfl)

theorem derivative_1141_13 : e1141.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1140_13 derivative_121_13).trans (by with_unfolding_all rfl)

theorem derivative_1142_13 : e1142.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1141_13) (congrArg (Expr.smartMul e1141) derivative_182_13)).trans (by with_unfolding_all rfl)

theorem derivative_1140_14 : e1140.diff ⟨14, by decide⟩ = e13485 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_14) (congrArg (Expr.smartMul e62) derivative_125_14)).trans (by with_unfolding_all rfl)

theorem derivative_1141_14 : e1141.diff ⟨14, by decide⟩ = e13486 := (congrArg₂ Expr.smartAdd derivative_1140_14 derivative_121_14).trans (by with_unfolding_all rfl)

theorem derivative_1142_14 : e1142.diff ⟨14, by decide⟩ = e13489 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1141_14) (congrArg (Expr.smartMul e1141) derivative_182_14)).trans (by with_unfolding_all rfl)

theorem derivative_1140_15 : e1140.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_15) (congrArg (Expr.smartMul e62) derivative_125_15)).trans (by with_unfolding_all rfl)

theorem derivative_1141_15 : e1141.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1140_15 derivative_121_15).trans (by with_unfolding_all rfl)

theorem derivative_1142_15 : e1142.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1141_15) (congrArg (Expr.smartMul e1141) derivative_182_15)).trans (by with_unfolding_all rfl)

theorem derivative_1140_16 : e1140.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_16) (congrArg (Expr.smartMul e62) derivative_125_16)).trans (by with_unfolding_all rfl)

theorem derivative_1141_16 : e1141.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1140_16 derivative_121_16).trans (by with_unfolding_all rfl)

theorem derivative_1142_16 : e1142.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1141_16) (congrArg (Expr.smartMul e1141) derivative_182_16)).trans (by with_unfolding_all rfl)

theorem derivative_1140_17 : e1140.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_17) (congrArg (Expr.smartMul e62) derivative_125_17)).trans (by with_unfolding_all rfl)

theorem derivative_1141_17 : e1141.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1140_17 derivative_121_17).trans (by with_unfolding_all rfl)

theorem derivative_1142_17 : e1142.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1141_17) (congrArg (Expr.smartMul e1141) derivative_182_17)).trans (by with_unfolding_all rfl)

theorem derivative_194_0 : e194.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_0).trans (by with_unfolding_all rfl)

theorem derivative_1143_0 : e1143.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_0) (congrArg (Expr.smartMul e2) derivative_194_0)).trans (by with_unfolding_all rfl)

theorem derivative_191_0 : e191.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_0) (congrArg (Expr.smartMul e6) derivative_6_0)).trans (by with_unfolding_all rfl)

theorem derivative_192_0 : e192.diff ⟨0, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_0).trans (by with_unfolding_all rfl)

theorem derivative_193_0 : e193.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_0).trans (by with_unfolding_all rfl)

theorem derivative_1144_0 : e1144.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1143_0) (congrArg (Expr.smartMul e1143) derivative_193_0)).trans (by with_unfolding_all rfl)

theorem derivative_1145_0 : e1145.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1144_0) (congrArg (Expr.smartMul e1144) derivative_5_0)).trans (by with_unfolding_all rfl)

theorem derivative_1146_0 : e1146.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_0) (congrArg (Expr.smartMul e2) derivative_6_0)).trans (by with_unfolding_all rfl)

theorem derivative_1147_0 : e1147.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1146_0) (congrArg (Expr.smartMul e1146) derivative_7_0)).trans (by with_unfolding_all rfl)

theorem derivative_1148_0 : e1148.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1145_0 derivative_1147_0).trans (by with_unfolding_all rfl)

theorem derivative_1149_0 : e1149.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1148_0) (congrArg (Expr.smartMul e1148) derivative_10_0)).trans (by with_unfolding_all rfl)

theorem derivative_1150_0 : e1150.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1148_0) (congrArg (Expr.smartMul e1148) derivative_8_0)).trans (by with_unfolding_all rfl)

theorem derivative_1151_0 : e1151.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1150_0 derivative_1150_0).trans (by with_unfolding_all rfl)

theorem derivative_203_0 : e203.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_0) (congrArg (Expr.smartMul e30) derivative_13_0)).trans (by with_unfolding_all rfl)

theorem derivative_204_0 : e204.diff ⟨0, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_0).trans (by with_unfolding_all rfl)

theorem derivative_1152_0 : e1152.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1151_0) (congrArg (Expr.smartMul e1151) derivative_204_0)).trans (by with_unfolding_all rfl)

theorem derivative_200_0 : e200.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_0) (congrArg (Expr.smartMul e30) derivative_30_0)).trans (by with_unfolding_all rfl)

theorem derivative_201_0 : e201.diff ⟨0, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_0).trans (by with_unfolding_all rfl)

theorem derivative_202_0 : e202.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_0).trans (by with_unfolding_all rfl)

theorem derivative_1153_0 : e1153.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1152_0) (congrArg (Expr.smartMul e1152) derivative_202_0)).trans (by with_unfolding_all rfl)

theorem derivative_1154_0 : e1154.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1153_0) (congrArg (Expr.smartMul e1153) derivative_8_0)).trans (by with_unfolding_all rfl)

theorem derivative_1155_0 : e1155.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1148_0) (congrArg (Expr.smartMul e1148) derivative_31_0)).trans (by with_unfolding_all rfl)

theorem derivative_1156_0 : e1156.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_0 derivative_1155_0).trans (by with_unfolding_all rfl)

theorem derivative_1157_0 : e1157.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1156_0) (congrArg (Expr.smartMul e1156) derivative_32_0)).trans (by with_unfolding_all rfl)

theorem derivative_1158_0 : e1158.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1157_0 derivative_1157_0).trans (by with_unfolding_all rfl)

theorem derivative_1159_0 : e1159.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1158_0).trans (by with_unfolding_all rfl)

theorem derivative_1160_0 : e1160.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1159_0) (congrArg (Expr.smartMul e1159) derivative_199_0)).trans (by with_unfolding_all rfl)

theorem derivative_1161_0 : e1161.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1160_0) (congrArg (Expr.smartMul e1160) derivative_197_0)).trans (by with_unfolding_all rfl)

theorem derivative_1162_0 : e1162.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1161_0) (congrArg (Expr.smartMul e1161) derivative_68_0)).trans (by with_unfolding_all rfl)

theorem derivative_1163_0 : e1163.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1156_0) (congrArg (Expr.smartMul e1156) derivative_67_0)).trans (by with_unfolding_all rfl)

theorem derivative_1164_0 : e1164.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1163_0) (congrArg (Expr.smartMul e1163) derivative_69_0)).trans (by with_unfolding_all rfl)

theorem derivative_1165_0 : e1165.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1162_0 derivative_1164_0).trans (by with_unfolding_all rfl)

theorem derivative_1166_0 : e1166.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1149_0 derivative_1165_0).trans (by with_unfolding_all rfl)

theorem derivative_1167_0 : e1167.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1166_0) (congrArg (Expr.smartMul e1166) derivative_66_0)).trans (by with_unfolding_all rfl)

theorem derivative_1168_0 : e1168.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1160_0) (congrArg (Expr.smartMul e1160) derivative_42_0)).trans (by with_unfolding_all rfl)

theorem derivative_1169_0 : e1169.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1156_0) (congrArg (Expr.smartMul e1156) derivative_26_0)).trans (by with_unfolding_all rfl)

theorem derivative_1170_0 : e1170.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1169_0).trans (by with_unfolding_all rfl)

theorem derivative_1171_0 : e1171.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1168_0 derivative_1170_0).trans (by with_unfolding_all rfl)

theorem derivative_1172_0 : e1172.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1171_0) (congrArg (Expr.smartMul e1171) derivative_52_0)).trans (by with_unfolding_all rfl)

theorem derivative_1173_0 : e1173.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1156_0) (congrArg (Expr.smartMul e1156) derivative_42_0)).trans (by with_unfolding_all rfl)

theorem derivative_1174_0 : e1174.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1160_0) (congrArg (Expr.smartMul e1160) derivative_26_0)).trans (by with_unfolding_all rfl)

theorem derivative_1175_0 : e1175.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_0 derivative_1174_0).trans (by with_unfolding_all rfl)

theorem derivative_1176_0 : e1176.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1175_0) (congrArg (Expr.smartMul e1175) derivative_45_0)).trans (by with_unfolding_all rfl)

theorem derivative_1177_0 : e1177.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1176_0 derivative_1176_0).trans (by with_unfolding_all rfl)

theorem derivative_1178_0 : e1178.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1177_0).trans (by with_unfolding_all rfl)

theorem derivative_1179_0 : e1179.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e214) derivative_1178_0) (congrArg (Expr.smartMul e1178) derivative_214_0)).trans (by with_unfolding_all rfl)

theorem derivative_1180_0 : e1180.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1179_0) (congrArg (Expr.smartMul e1179) derivative_42_0)).trans (by with_unfolding_all rfl)

theorem derivative_1181_0 : e1181.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1175_0) (congrArg (Expr.smartMul e1175) derivative_26_0)).trans (by with_unfolding_all rfl)

theorem derivative_1182_0 : e1182.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1180_0 derivative_1181_0).trans (by with_unfolding_all rfl)

theorem derivative_1183_0 : e1183.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1182_0) (congrArg (Expr.smartMul e1182) derivative_56_0)).trans (by with_unfolding_all rfl)

theorem derivative_1184_0 : e1184.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1172_0 derivative_1183_0).trans (by with_unfolding_all rfl)

theorem derivative_1185_0 : e1185.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1184_0) (congrArg (Expr.smartMul e1184) derivative_207_0)).trans (by with_unfolding_all rfl)

theorem derivative_1186_0 : e1186.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1185_0) (congrArg (Expr.smartMul e1185) derivative_63_0)).trans (by with_unfolding_all rfl)

theorem derivative_1187_0 : e1187.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1179_0) (congrArg (Expr.smartMul e1179) derivative_38_0)).trans (by with_unfolding_all rfl)

theorem derivative_1188_0 : e1188.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1160_0) (congrArg (Expr.smartMul e1160) derivative_49_0)).trans (by with_unfolding_all rfl)

theorem derivative_1189_0 : e1189.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1187_0 derivative_1188_0).trans (by with_unfolding_all rfl)

theorem derivative_1190_0 : e1190.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1189_0) (congrArg (Expr.smartMul e1189) derivative_65_0)).trans (by with_unfolding_all rfl)

theorem derivative_1191_0 : e1191.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1186_0 derivative_1190_0).trans (by with_unfolding_all rfl)

theorem derivative_1192_0 : e1192.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1191_0) (congrArg (Expr.smartMul e1191) derivative_71_0)).trans (by with_unfolding_all rfl)

theorem derivative_1193_0 : e1193.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1167_0 derivative_1192_0).trans (by with_unfolding_all rfl)

theorem derivative_1194_0 : e1194.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e217) derivative_1182_0) (congrArg (Expr.smartMul e1182) derivative_217_0)).trans (by with_unfolding_all rfl)

theorem derivative_1195_0 : e1195.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1194_0) (congrArg (Expr.smartMul e1194) derivative_60_0)).trans (by with_unfolding_all rfl)

theorem derivative_1196_0 : e1196.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1175_0) (congrArg (Expr.smartMul e1175) derivative_42_0)).trans (by with_unfolding_all rfl)

theorem derivative_1197_0 : e1197.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1179_0) (congrArg (Expr.smartMul e1179) derivative_26_0)).trans (by with_unfolding_all rfl)

theorem derivative_1198_0 : e1198.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1197_0).trans (by with_unfolding_all rfl)

theorem derivative_1199_0 : e1199.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1196_0 derivative_1198_0).trans (by with_unfolding_all rfl)

theorem derivative_1200_0 : e1200.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1199_0) (congrArg (Expr.smartMul e1199) derivative_61_0)).trans (by with_unfolding_all rfl)

theorem derivative_1201_0 : e1201.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1195_0 derivative_1200_0).trans (by with_unfolding_all rfl)

theorem derivative_1202_0 : e1202.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1201_0) (congrArg (Expr.smartMul e1201) derivative_73_0)).trans (by with_unfolding_all rfl)

theorem derivative_1203_0 : e1203.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_0 derivative_1202_0).trans (by with_unfolding_all rfl)

theorem derivative_1204_0 : e1204.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1201_0) (congrArg (Expr.smartMul e1201) derivative_62_0)).trans (by with_unfolding_all rfl)

theorem derivative_1205_0 : e1205.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1204_0 derivative_1204_0).trans (by with_unfolding_all rfl)

theorem derivative_1206_0 : e1206.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1205_0) (congrArg (Expr.smartMul e1205) derivative_227_0)).trans (by with_unfolding_all rfl)

theorem derivative_1207_0 : e1207.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e225) derivative_1206_0) (congrArg (Expr.smartMul e1206) derivative_225_0)).trans (by with_unfolding_all rfl)

theorem derivative_1208_0 : e1208.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1207_0) (congrArg (Expr.smartMul e1207) derivative_62_0)).trans (by with_unfolding_all rfl)

theorem derivative_1209_0 : e1209.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1201_0) (congrArg (Expr.smartMul e1201) derivative_90_0)).trans (by with_unfolding_all rfl)

theorem derivative_1210_0 : e1210.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_0 derivative_1209_0).trans (by with_unfolding_all rfl)

theorem derivative_1211_0 : e1211.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1210_0) (congrArg (Expr.smartMul e1210) derivative_91_0)).trans (by with_unfolding_all rfl)

theorem derivative_1212_0 : e1212.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1211_0 derivative_1211_0).trans (by with_unfolding_all rfl)

theorem derivative_1213_0 : e1213.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1212_0).trans (by with_unfolding_all rfl)

theorem derivative_1214_0 : e1214.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e222) derivative_1213_0) (congrArg (Expr.smartMul e1213) derivative_222_0)).trans (by with_unfolding_all rfl)

theorem derivative_1215_0 : e1215.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e220) derivative_1214_0) (congrArg (Expr.smartMul e1214) derivative_220_0)).trans (by with_unfolding_all rfl)

theorem derivative_1216_0 : e1216.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1215_0) (congrArg (Expr.smartMul e1215) derivative_126_0)).trans (by with_unfolding_all rfl)

theorem derivative_1217_0 : e1217.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1210_0) (congrArg (Expr.smartMul e1210) derivative_67_0)).trans (by with_unfolding_all rfl)

theorem derivative_1218_0 : e1218.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1217_0) (congrArg (Expr.smartMul e1217) derivative_127_0)).trans (by with_unfolding_all rfl)

theorem derivative_1219_0 : e1219.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1216_0 derivative_1218_0).trans (by with_unfolding_all rfl)

theorem derivative_1220_0 : e1220.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1203_0 derivative_1219_0).trans (by with_unfolding_all rfl)

theorem derivative_1221_0 : e1221.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1220_0) (congrArg (Expr.smartMul e1220) derivative_125_0)).trans (by with_unfolding_all rfl)

theorem derivative_1222_0 : e1222.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1214_0) (congrArg (Expr.smartMul e1214) derivative_101_0)).trans (by with_unfolding_all rfl)

theorem derivative_1223_0 : e1223.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1210_0) (congrArg (Expr.smartMul e1210) derivative_86_0)).trans (by with_unfolding_all rfl)

theorem derivative_1224_0 : e1224.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1223_0).trans (by with_unfolding_all rfl)

theorem derivative_1225_0 : e1225.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1222_0 derivative_1224_0).trans (by with_unfolding_all rfl)

theorem derivative_1226_0 : e1226.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1225_0) (congrArg (Expr.smartMul e1225) derivative_111_0)).trans (by with_unfolding_all rfl)

theorem derivative_1227_0 : e1227.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1210_0) (congrArg (Expr.smartMul e1210) derivative_101_0)).trans (by with_unfolding_all rfl)

theorem derivative_1228_0 : e1228.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1214_0) (congrArg (Expr.smartMul e1214) derivative_86_0)).trans (by with_unfolding_all rfl)

theorem derivative_1229_0 : e1229.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_0 derivative_1228_0).trans (by with_unfolding_all rfl)

theorem derivative_1230_0 : e1230.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1229_0) (congrArg (Expr.smartMul e1229) derivative_104_0)).trans (by with_unfolding_all rfl)

theorem derivative_1231_0 : e1231.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1230_0 derivative_1230_0).trans (by with_unfolding_all rfl)

theorem derivative_1232_0 : e1232.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1231_0).trans (by with_unfolding_all rfl)

theorem derivative_1233_0 : e1233.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e237) derivative_1232_0) (congrArg (Expr.smartMul e1232) derivative_237_0)).trans (by with_unfolding_all rfl)

theorem derivative_1234_0 : e1234.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1233_0) (congrArg (Expr.smartMul e1233) derivative_101_0)).trans (by with_unfolding_all rfl)

theorem derivative_1235_0 : e1235.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1229_0) (congrArg (Expr.smartMul e1229) derivative_86_0)).trans (by with_unfolding_all rfl)

theorem derivative_1236_0 : e1236.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1234_0 derivative_1235_0).trans (by with_unfolding_all rfl)

theorem derivative_1237_0 : e1237.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1236_0) (congrArg (Expr.smartMul e1236) derivative_115_0)).trans (by with_unfolding_all rfl)

theorem derivative_1238_0 : e1238.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1226_0 derivative_1237_0).trans (by with_unfolding_all rfl)

theorem derivative_1239_0 : e1239.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e230) derivative_1238_0) (congrArg (Expr.smartMul e1238) derivative_230_0)).trans (by with_unfolding_all rfl)

theorem derivative_1240_0 : e1240.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1239_0) (congrArg (Expr.smartMul e1239) derivative_122_0)).trans (by with_unfolding_all rfl)

theorem derivative_1241_0 : e1241.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1233_0) (congrArg (Expr.smartMul e1233) derivative_97_0)).trans (by with_unfolding_all rfl)

theorem derivative_1242_0 : e1242.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1214_0) (congrArg (Expr.smartMul e1214) derivative_108_0)).trans (by with_unfolding_all rfl)

theorem derivative_1243_0 : e1243.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1241_0 derivative_1242_0).trans (by with_unfolding_all rfl)

theorem derivative_1244_0 : e1244.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1243_0) (congrArg (Expr.smartMul e1243) derivative_124_0)).trans (by with_unfolding_all rfl)

theorem derivative_1245_0 : e1245.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1240_0 derivative_1244_0).trans (by with_unfolding_all rfl)

theorem derivative_1246_0 : e1246.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1245_0) (congrArg (Expr.smartMul e1245) derivative_129_0)).trans (by with_unfolding_all rfl)

theorem derivative_1247_0 : e1247.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1221_0 derivative_1246_0).trans (by with_unfolding_all rfl)

theorem derivative_1248_0 : e1248.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e240) derivative_1236_0) (congrArg (Expr.smartMul e1236) derivative_240_0)).trans (by with_unfolding_all rfl)

theorem derivative_1249_0 : e1249.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1248_0) (congrArg (Expr.smartMul e1248) derivative_119_0)).trans (by with_unfolding_all rfl)

theorem derivative_1250_0 : e1250.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1229_0) (congrArg (Expr.smartMul e1229) derivative_101_0)).trans (by with_unfolding_all rfl)

theorem derivative_1251_0 : e1251.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1233_0) (congrArg (Expr.smartMul e1233) derivative_86_0)).trans (by with_unfolding_all rfl)

theorem derivative_1252_0 : e1252.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1251_0).trans (by with_unfolding_all rfl)

theorem derivative_1253_0 : e1253.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1250_0 derivative_1252_0).trans (by with_unfolding_all rfl)

theorem derivative_1254_0 : e1254.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1253_0) (congrArg (Expr.smartMul e1253) derivative_120_0)).trans (by with_unfolding_all rfl)

theorem derivative_1255_0 : e1255.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1249_0 derivative_1254_0).trans (by with_unfolding_all rfl)

theorem derivative_1256_0 : e1256.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1255_0) (congrArg (Expr.smartMul e1255) derivative_73_0)).trans (by with_unfolding_all rfl)

theorem derivative_1257_0 : e1257.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_0 derivative_1256_0).trans (by with_unfolding_all rfl)

theorem derivative_1258_0 : e1258.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1255_0) (congrArg (Expr.smartMul e1255) derivative_121_0)).trans (by with_unfolding_all rfl)

theorem derivative_1259_0 : e1259.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1258_0 derivative_1258_0).trans (by with_unfolding_all rfl)

theorem derivative_1260_0 : e1260.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e250) derivative_1259_0) (congrArg (Expr.smartMul e1259) derivative_250_0)).trans (by with_unfolding_all rfl)

theorem derivative_1261_0 : e1261.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1260_0) (congrArg (Expr.smartMul e1260) derivative_248_0)).trans (by with_unfolding_all rfl)

theorem derivative_1262_0 : e1262.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1261_0) (congrArg (Expr.smartMul e1261) derivative_121_0)).trans (by with_unfolding_all rfl)

theorem derivative_1263_0 : e1263.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1255_0) (congrArg (Expr.smartMul e1255) derivative_147_0)).trans (by with_unfolding_all rfl)

theorem derivative_1264_0 : e1264.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_0 derivative_1263_0).trans (by with_unfolding_all rfl)

theorem derivative_1265_0 : e1265.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1264_0) (congrArg (Expr.smartMul e1264) derivative_148_0)).trans (by with_unfolding_all rfl)

theorem derivative_1266_0 : e1266.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1265_0 derivative_1265_0).trans (by with_unfolding_all rfl)

theorem derivative_1267_0 : e1267.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1266_0).trans (by with_unfolding_all rfl)

theorem derivative_1268_0 : e1268.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1267_0) (congrArg (Expr.smartMul e1267) derivative_245_0)).trans (by with_unfolding_all rfl)

theorem derivative_1269_0 : e1269.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1268_0) (congrArg (Expr.smartMul e1268) derivative_243_0)).trans (by with_unfolding_all rfl)

theorem derivative_1270_0 : e1270.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1269_0) (congrArg (Expr.smartMul e1269) derivative_183_0)).trans (by with_unfolding_all rfl)

theorem derivative_1271_0 : e1271.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1264_0) (congrArg (Expr.smartMul e1264) derivative_67_0)).trans (by with_unfolding_all rfl)

theorem derivative_1272_0 : e1272.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1271_0) (congrArg (Expr.smartMul e1271) derivative_184_0)).trans (by with_unfolding_all rfl)

theorem derivative_1273_0 : e1273.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1270_0 derivative_1272_0).trans (by with_unfolding_all rfl)

theorem derivative_1274_0 : e1274.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1257_0 derivative_1273_0).trans (by with_unfolding_all rfl)

theorem derivative_1275_0 : e1275.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1274_0) (congrArg (Expr.smartMul e1274) derivative_182_0)).trans (by with_unfolding_all rfl)

theorem derivative_1276_0 : e1276.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1268_0) (congrArg (Expr.smartMul e1268) derivative_158_0)).trans (by with_unfolding_all rfl)

theorem derivative_1277_0 : e1277.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1264_0) (congrArg (Expr.smartMul e1264) derivative_143_0)).trans (by with_unfolding_all rfl)

theorem derivative_1278_0 : e1278.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1277_0).trans (by with_unfolding_all rfl)

theorem derivative_1279_0 : e1279.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1276_0 derivative_1278_0).trans (by with_unfolding_all rfl)

theorem derivative_1280_0 : e1280.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1279_0) (congrArg (Expr.smartMul e1279) derivative_168_0)).trans (by with_unfolding_all rfl)

theorem derivative_1281_0 : e1281.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1264_0) (congrArg (Expr.smartMul e1264) derivative_158_0)).trans (by with_unfolding_all rfl)

theorem derivative_1282_0 : e1282.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1268_0) (congrArg (Expr.smartMul e1268) derivative_143_0)).trans (by with_unfolding_all rfl)

theorem derivative_1283_0 : e1283.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1281_0 derivative_1282_0).trans (by with_unfolding_all rfl)

theorem derivative_1284_0 : e1284.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1283_0) (congrArg (Expr.smartMul e1283) derivative_161_0)).trans (by with_unfolding_all rfl)

theorem derivative_1285_0 : e1285.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1284_0 derivative_1284_0).trans (by with_unfolding_all rfl)

theorem derivative_1286_0 : e1286.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1285_0).trans (by with_unfolding_all rfl)

theorem derivative_1287_0 : e1287.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1286_0) (congrArg (Expr.smartMul e1286) derivative_260_0)).trans (by with_unfolding_all rfl)

theorem derivative_1288_0 : e1288.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1287_0) (congrArg (Expr.smartMul e1287) derivative_158_0)).trans (by with_unfolding_all rfl)

theorem derivative_1289_0 : e1289.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1283_0) (congrArg (Expr.smartMul e1283) derivative_143_0)).trans (by with_unfolding_all rfl)

theorem derivative_1290_0 : e1290.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1288_0 derivative_1289_0).trans (by with_unfolding_all rfl)

theorem derivative_1291_0 : e1291.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1290_0) (congrArg (Expr.smartMul e1290) derivative_172_0)).trans (by with_unfolding_all rfl)

theorem derivative_1292_0 : e1292.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1280_0 derivative_1291_0).trans (by with_unfolding_all rfl)

theorem derivative_1293_0 : e1293.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1292_0) (congrArg (Expr.smartMul e1292) derivative_253_0)).trans (by with_unfolding_all rfl)

theorem derivative_1294_0 : e1294.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1293_0) (congrArg (Expr.smartMul e1293) derivative_179_0)).trans (by with_unfolding_all rfl)

theorem derivative_1295_0 : e1295.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1287_0) (congrArg (Expr.smartMul e1287) derivative_154_0)).trans (by with_unfolding_all rfl)

theorem derivative_1296_0 : e1296.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1268_0) (congrArg (Expr.smartMul e1268) derivative_165_0)).trans (by with_unfolding_all rfl)

theorem derivative_1297_0 : e1297.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1295_0 derivative_1296_0).trans (by with_unfolding_all rfl)

theorem derivative_1298_0 : e1298.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1297_0) (congrArg (Expr.smartMul e1297) derivative_181_0)).trans (by with_unfolding_all rfl)

theorem derivative_1299_0 : e1299.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1294_0 derivative_1298_0).trans (by with_unfolding_all rfl)

theorem derivative_1300_0 : e1300.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1299_0) (congrArg (Expr.smartMul e1299) derivative_186_0)).trans (by with_unfolding_all rfl)

theorem derivative_1301_0 : e1301.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1275_0 derivative_1300_0).trans (by with_unfolding_all rfl)

theorem derivative_1302_0 : e1302.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1290_0) (congrArg (Expr.smartMul e1290) derivative_263_0)).trans (by with_unfolding_all rfl)

theorem derivative_1303_0 : e1303.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1302_0) (congrArg (Expr.smartMul e1302) derivative_176_0)).trans (by with_unfolding_all rfl)

theorem derivative_1304_0 : e1304.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1283_0) (congrArg (Expr.smartMul e1283) derivative_158_0)).trans (by with_unfolding_all rfl)

theorem derivative_1305_0 : e1305.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1287_0) (congrArg (Expr.smartMul e1287) derivative_143_0)).trans (by with_unfolding_all rfl)

theorem derivative_1306_0 : e1306.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1305_0).trans (by with_unfolding_all rfl)

theorem derivative_1307_0 : e1307.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1304_0 derivative_1306_0).trans (by with_unfolding_all rfl)

theorem derivative_1308_0 : e1308.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1307_0) (congrArg (Expr.smartMul e1307) derivative_177_0)).trans (by with_unfolding_all rfl)

theorem derivative_1309_0 : e1309.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1303_0 derivative_1308_0).trans (by with_unfolding_all rfl)

theorem derivative_1310_0 : e1310.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1309_0) (congrArg (Expr.smartMul e1309) derivative_188_0)).trans (by with_unfolding_all rfl)

theorem derivative_1311_0 : e1311.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1301_0 derivative_1310_0).trans (by with_unfolding_all rfl)

theorem derivative_194_1 : e194.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_1).trans (by with_unfolding_all rfl)

theorem derivative_1143_1 : e1143.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_1) (congrArg (Expr.smartMul e2) derivative_194_1)).trans (by with_unfolding_all rfl)

theorem derivative_191_1 : e191.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_1) (congrArg (Expr.smartMul e6) derivative_6_1)).trans (by with_unfolding_all rfl)

theorem derivative_192_1 : e192.diff ⟨1, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_1).trans (by with_unfolding_all rfl)

theorem derivative_193_1 : e193.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_1).trans (by with_unfolding_all rfl)

theorem derivative_1144_1 : e1144.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1143_1) (congrArg (Expr.smartMul e1143) derivative_193_1)).trans (by with_unfolding_all rfl)

theorem derivative_1145_1 : e1145.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1144_1) (congrArg (Expr.smartMul e1144) derivative_5_1)).trans (by with_unfolding_all rfl)

theorem derivative_1146_1 : e1146.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_1) (congrArg (Expr.smartMul e2) derivative_6_1)).trans (by with_unfolding_all rfl)

theorem derivative_1147_1 : e1147.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1146_1) (congrArg (Expr.smartMul e1146) derivative_7_1)).trans (by with_unfolding_all rfl)

theorem derivative_1148_1 : e1148.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1145_1 derivative_1147_1).trans (by with_unfolding_all rfl)

theorem derivative_1149_1 : e1149.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1148_1) (congrArg (Expr.smartMul e1148) derivative_10_1)).trans (by with_unfolding_all rfl)

theorem derivative_1150_1 : e1150.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1148_1) (congrArg (Expr.smartMul e1148) derivative_8_1)).trans (by with_unfolding_all rfl)

theorem derivative_1151_1 : e1151.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1150_1 derivative_1150_1).trans (by with_unfolding_all rfl)

theorem derivative_203_1 : e203.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_1) (congrArg (Expr.smartMul e30) derivative_13_1)).trans (by with_unfolding_all rfl)

theorem derivative_204_1 : e204.diff ⟨1, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_1).trans (by with_unfolding_all rfl)

theorem derivative_1152_1 : e1152.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1151_1) (congrArg (Expr.smartMul e1151) derivative_204_1)).trans (by with_unfolding_all rfl)

theorem derivative_200_1 : e200.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_1) (congrArg (Expr.smartMul e30) derivative_30_1)).trans (by with_unfolding_all rfl)

theorem derivative_201_1 : e201.diff ⟨1, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_1).trans (by with_unfolding_all rfl)

theorem derivative_202_1 : e202.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_1).trans (by with_unfolding_all rfl)

theorem derivative_1153_1 : e1153.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1152_1) (congrArg (Expr.smartMul e1152) derivative_202_1)).trans (by with_unfolding_all rfl)

theorem derivative_1154_1 : e1154.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1153_1) (congrArg (Expr.smartMul e1153) derivative_8_1)).trans (by with_unfolding_all rfl)

theorem derivative_1155_1 : e1155.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1148_1) (congrArg (Expr.smartMul e1148) derivative_31_1)).trans (by with_unfolding_all rfl)

theorem derivative_1156_1 : e1156.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_1 derivative_1155_1).trans (by with_unfolding_all rfl)

theorem derivative_1157_1 : e1157.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1156_1) (congrArg (Expr.smartMul e1156) derivative_32_1)).trans (by with_unfolding_all rfl)

theorem derivative_1158_1 : e1158.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1157_1 derivative_1157_1).trans (by with_unfolding_all rfl)

theorem derivative_1159_1 : e1159.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1158_1).trans (by with_unfolding_all rfl)

theorem derivative_1160_1 : e1160.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1159_1) (congrArg (Expr.smartMul e1159) derivative_199_1)).trans (by with_unfolding_all rfl)

theorem derivative_1161_1 : e1161.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1160_1) (congrArg (Expr.smartMul e1160) derivative_197_1)).trans (by with_unfolding_all rfl)

theorem derivative_1162_1 : e1162.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1161_1) (congrArg (Expr.smartMul e1161) derivative_68_1)).trans (by with_unfolding_all rfl)

theorem derivative_1163_1 : e1163.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1156_1) (congrArg (Expr.smartMul e1156) derivative_67_1)).trans (by with_unfolding_all rfl)

theorem derivative_1164_1 : e1164.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1163_1) (congrArg (Expr.smartMul e1163) derivative_69_1)).trans (by with_unfolding_all rfl)

theorem derivative_1165_1 : e1165.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1162_1 derivative_1164_1).trans (by with_unfolding_all rfl)

theorem derivative_1166_1 : e1166.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1149_1 derivative_1165_1).trans (by with_unfolding_all rfl)

theorem derivative_1167_1 : e1167.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1166_1) (congrArg (Expr.smartMul e1166) derivative_66_1)).trans (by with_unfolding_all rfl)

theorem derivative_1168_1 : e1168.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1160_1) (congrArg (Expr.smartMul e1160) derivative_42_1)).trans (by with_unfolding_all rfl)

theorem derivative_1169_1 : e1169.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1156_1) (congrArg (Expr.smartMul e1156) derivative_26_1)).trans (by with_unfolding_all rfl)

theorem derivative_1170_1 : e1170.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1169_1).trans (by with_unfolding_all rfl)

theorem derivative_1171_1 : e1171.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1168_1 derivative_1170_1).trans (by with_unfolding_all rfl)

theorem derivative_1172_1 : e1172.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1171_1) (congrArg (Expr.smartMul e1171) derivative_52_1)).trans (by with_unfolding_all rfl)

theorem derivative_1173_1 : e1173.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1156_1) (congrArg (Expr.smartMul e1156) derivative_42_1)).trans (by with_unfolding_all rfl)

theorem derivative_1174_1 : e1174.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1160_1) (congrArg (Expr.smartMul e1160) derivative_26_1)).trans (by with_unfolding_all rfl)

theorem derivative_1175_1 : e1175.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_1 derivative_1174_1).trans (by with_unfolding_all rfl)

theorem derivative_1176_1 : e1176.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1175_1) (congrArg (Expr.smartMul e1175) derivative_45_1)).trans (by with_unfolding_all rfl)

theorem derivative_1177_1 : e1177.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1176_1 derivative_1176_1).trans (by with_unfolding_all rfl)

theorem derivative_1178_1 : e1178.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1177_1).trans (by with_unfolding_all rfl)

theorem derivative_1179_1 : e1179.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e214) derivative_1178_1) (congrArg (Expr.smartMul e1178) derivative_214_1)).trans (by with_unfolding_all rfl)

theorem derivative_1180_1 : e1180.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1179_1) (congrArg (Expr.smartMul e1179) derivative_42_1)).trans (by with_unfolding_all rfl)

theorem derivative_1181_1 : e1181.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1175_1) (congrArg (Expr.smartMul e1175) derivative_26_1)).trans (by with_unfolding_all rfl)

theorem derivative_1182_1 : e1182.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1180_1 derivative_1181_1).trans (by with_unfolding_all rfl)

theorem derivative_1183_1 : e1183.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1182_1) (congrArg (Expr.smartMul e1182) derivative_56_1)).trans (by with_unfolding_all rfl)

theorem derivative_1184_1 : e1184.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1172_1 derivative_1183_1).trans (by with_unfolding_all rfl)

theorem derivative_1185_1 : e1185.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1184_1) (congrArg (Expr.smartMul e1184) derivative_207_1)).trans (by with_unfolding_all rfl)

theorem derivative_1186_1 : e1186.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1185_1) (congrArg (Expr.smartMul e1185) derivative_63_1)).trans (by with_unfolding_all rfl)

theorem derivative_1187_1 : e1187.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1179_1) (congrArg (Expr.smartMul e1179) derivative_38_1)).trans (by with_unfolding_all rfl)

theorem derivative_1188_1 : e1188.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1160_1) (congrArg (Expr.smartMul e1160) derivative_49_1)).trans (by with_unfolding_all rfl)

theorem derivative_1189_1 : e1189.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1187_1 derivative_1188_1).trans (by with_unfolding_all rfl)

theorem derivative_1190_1 : e1190.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1189_1) (congrArg (Expr.smartMul e1189) derivative_65_1)).trans (by with_unfolding_all rfl)

theorem derivative_1191_1 : e1191.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1186_1 derivative_1190_1).trans (by with_unfolding_all rfl)

theorem derivative_1192_1 : e1192.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1191_1) (congrArg (Expr.smartMul e1191) derivative_71_1)).trans (by with_unfolding_all rfl)

theorem derivative_1193_1 : e1193.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1167_1 derivative_1192_1).trans (by with_unfolding_all rfl)

theorem derivative_1194_1 : e1194.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e217) derivative_1182_1) (congrArg (Expr.smartMul e1182) derivative_217_1)).trans (by with_unfolding_all rfl)

theorem derivative_1195_1 : e1195.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1194_1) (congrArg (Expr.smartMul e1194) derivative_60_1)).trans (by with_unfolding_all rfl)

theorem derivative_1196_1 : e1196.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1175_1) (congrArg (Expr.smartMul e1175) derivative_42_1)).trans (by with_unfolding_all rfl)

theorem derivative_1197_1 : e1197.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1179_1) (congrArg (Expr.smartMul e1179) derivative_26_1)).trans (by with_unfolding_all rfl)

theorem derivative_1198_1 : e1198.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1197_1).trans (by with_unfolding_all rfl)

theorem derivative_1199_1 : e1199.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1196_1 derivative_1198_1).trans (by with_unfolding_all rfl)

theorem derivative_1200_1 : e1200.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1199_1) (congrArg (Expr.smartMul e1199) derivative_61_1)).trans (by with_unfolding_all rfl)

theorem derivative_1201_1 : e1201.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1195_1 derivative_1200_1).trans (by with_unfolding_all rfl)

theorem derivative_1202_1 : e1202.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1201_1) (congrArg (Expr.smartMul e1201) derivative_73_1)).trans (by with_unfolding_all rfl)

theorem derivative_1203_1 : e1203.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_1 derivative_1202_1).trans (by with_unfolding_all rfl)

theorem derivative_1204_1 : e1204.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1201_1) (congrArg (Expr.smartMul e1201) derivative_62_1)).trans (by with_unfolding_all rfl)

theorem derivative_1205_1 : e1205.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1204_1 derivative_1204_1).trans (by with_unfolding_all rfl)

theorem derivative_1206_1 : e1206.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1205_1) (congrArg (Expr.smartMul e1205) derivative_227_1)).trans (by with_unfolding_all rfl)

theorem derivative_1207_1 : e1207.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e225) derivative_1206_1) (congrArg (Expr.smartMul e1206) derivative_225_1)).trans (by with_unfolding_all rfl)

theorem derivative_1208_1 : e1208.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1207_1) (congrArg (Expr.smartMul e1207) derivative_62_1)).trans (by with_unfolding_all rfl)

theorem derivative_1209_1 : e1209.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1201_1) (congrArg (Expr.smartMul e1201) derivative_90_1)).trans (by with_unfolding_all rfl)

theorem derivative_1210_1 : e1210.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_1 derivative_1209_1).trans (by with_unfolding_all rfl)

theorem derivative_1211_1 : e1211.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1210_1) (congrArg (Expr.smartMul e1210) derivative_91_1)).trans (by with_unfolding_all rfl)

theorem derivative_1212_1 : e1212.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1211_1 derivative_1211_1).trans (by with_unfolding_all rfl)

theorem derivative_1213_1 : e1213.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1212_1).trans (by with_unfolding_all rfl)

theorem derivative_1214_1 : e1214.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e222) derivative_1213_1) (congrArg (Expr.smartMul e1213) derivative_222_1)).trans (by with_unfolding_all rfl)

theorem derivative_1215_1 : e1215.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e220) derivative_1214_1) (congrArg (Expr.smartMul e1214) derivative_220_1)).trans (by with_unfolding_all rfl)

theorem derivative_1216_1 : e1216.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1215_1) (congrArg (Expr.smartMul e1215) derivative_126_1)).trans (by with_unfolding_all rfl)

theorem derivative_1217_1 : e1217.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1210_1) (congrArg (Expr.smartMul e1210) derivative_67_1)).trans (by with_unfolding_all rfl)

theorem derivative_1218_1 : e1218.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1217_1) (congrArg (Expr.smartMul e1217) derivative_127_1)).trans (by with_unfolding_all rfl)

theorem derivative_1219_1 : e1219.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1216_1 derivative_1218_1).trans (by with_unfolding_all rfl)

theorem derivative_1220_1 : e1220.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1203_1 derivative_1219_1).trans (by with_unfolding_all rfl)

theorem derivative_1221_1 : e1221.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1220_1) (congrArg (Expr.smartMul e1220) derivative_125_1)).trans (by with_unfolding_all rfl)

theorem derivative_1222_1 : e1222.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1214_1) (congrArg (Expr.smartMul e1214) derivative_101_1)).trans (by with_unfolding_all rfl)

theorem derivative_1223_1 : e1223.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1210_1) (congrArg (Expr.smartMul e1210) derivative_86_1)).trans (by with_unfolding_all rfl)

theorem derivative_1224_1 : e1224.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1223_1).trans (by with_unfolding_all rfl)

theorem derivative_1225_1 : e1225.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1222_1 derivative_1224_1).trans (by with_unfolding_all rfl)

theorem derivative_1226_1 : e1226.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1225_1) (congrArg (Expr.smartMul e1225) derivative_111_1)).trans (by with_unfolding_all rfl)

theorem derivative_1227_1 : e1227.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1210_1) (congrArg (Expr.smartMul e1210) derivative_101_1)).trans (by with_unfolding_all rfl)

theorem derivative_1228_1 : e1228.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1214_1) (congrArg (Expr.smartMul e1214) derivative_86_1)).trans (by with_unfolding_all rfl)

theorem derivative_1229_1 : e1229.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_1 derivative_1228_1).trans (by with_unfolding_all rfl)

theorem derivative_1230_1 : e1230.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1229_1) (congrArg (Expr.smartMul e1229) derivative_104_1)).trans (by with_unfolding_all rfl)

theorem derivative_1231_1 : e1231.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1230_1 derivative_1230_1).trans (by with_unfolding_all rfl)

theorem derivative_1232_1 : e1232.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1231_1).trans (by with_unfolding_all rfl)

theorem derivative_1233_1 : e1233.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e237) derivative_1232_1) (congrArg (Expr.smartMul e1232) derivative_237_1)).trans (by with_unfolding_all rfl)

theorem derivative_1234_1 : e1234.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1233_1) (congrArg (Expr.smartMul e1233) derivative_101_1)).trans (by with_unfolding_all rfl)

theorem derivative_1235_1 : e1235.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1229_1) (congrArg (Expr.smartMul e1229) derivative_86_1)).trans (by with_unfolding_all rfl)

theorem derivative_1236_1 : e1236.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1234_1 derivative_1235_1).trans (by with_unfolding_all rfl)

theorem derivative_1237_1 : e1237.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1236_1) (congrArg (Expr.smartMul e1236) derivative_115_1)).trans (by with_unfolding_all rfl)

theorem derivative_1238_1 : e1238.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1226_1 derivative_1237_1).trans (by with_unfolding_all rfl)

theorem derivative_1239_1 : e1239.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e230) derivative_1238_1) (congrArg (Expr.smartMul e1238) derivative_230_1)).trans (by with_unfolding_all rfl)

theorem derivative_1240_1 : e1240.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1239_1) (congrArg (Expr.smartMul e1239) derivative_122_1)).trans (by with_unfolding_all rfl)

theorem derivative_1241_1 : e1241.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1233_1) (congrArg (Expr.smartMul e1233) derivative_97_1)).trans (by with_unfolding_all rfl)

theorem derivative_1242_1 : e1242.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1214_1) (congrArg (Expr.smartMul e1214) derivative_108_1)).trans (by with_unfolding_all rfl)

theorem derivative_1243_1 : e1243.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1241_1 derivative_1242_1).trans (by with_unfolding_all rfl)

theorem derivative_1244_1 : e1244.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1243_1) (congrArg (Expr.smartMul e1243) derivative_124_1)).trans (by with_unfolding_all rfl)

theorem derivative_1245_1 : e1245.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1240_1 derivative_1244_1).trans (by with_unfolding_all rfl)

theorem derivative_1246_1 : e1246.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1245_1) (congrArg (Expr.smartMul e1245) derivative_129_1)).trans (by with_unfolding_all rfl)

theorem derivative_1247_1 : e1247.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1221_1 derivative_1246_1).trans (by with_unfolding_all rfl)

theorem derivative_1248_1 : e1248.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e240) derivative_1236_1) (congrArg (Expr.smartMul e1236) derivative_240_1)).trans (by with_unfolding_all rfl)

theorem derivative_1249_1 : e1249.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1248_1) (congrArg (Expr.smartMul e1248) derivative_119_1)).trans (by with_unfolding_all rfl)

theorem derivative_1250_1 : e1250.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1229_1) (congrArg (Expr.smartMul e1229) derivative_101_1)).trans (by with_unfolding_all rfl)

theorem derivative_1251_1 : e1251.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1233_1) (congrArg (Expr.smartMul e1233) derivative_86_1)).trans (by with_unfolding_all rfl)

theorem derivative_1252_1 : e1252.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1251_1).trans (by with_unfolding_all rfl)

theorem derivative_1253_1 : e1253.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1250_1 derivative_1252_1).trans (by with_unfolding_all rfl)

theorem derivative_1254_1 : e1254.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1253_1) (congrArg (Expr.smartMul e1253) derivative_120_1)).trans (by with_unfolding_all rfl)

theorem derivative_1255_1 : e1255.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1249_1 derivative_1254_1).trans (by with_unfolding_all rfl)

theorem derivative_1256_1 : e1256.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1255_1) (congrArg (Expr.smartMul e1255) derivative_73_1)).trans (by with_unfolding_all rfl)

theorem derivative_1257_1 : e1257.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_1 derivative_1256_1).trans (by with_unfolding_all rfl)

theorem derivative_1258_1 : e1258.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1255_1) (congrArg (Expr.smartMul e1255) derivative_121_1)).trans (by with_unfolding_all rfl)

theorem derivative_1259_1 : e1259.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1258_1 derivative_1258_1).trans (by with_unfolding_all rfl)

theorem derivative_1260_1 : e1260.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e250) derivative_1259_1) (congrArg (Expr.smartMul e1259) derivative_250_1)).trans (by with_unfolding_all rfl)

theorem derivative_1261_1 : e1261.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1260_1) (congrArg (Expr.smartMul e1260) derivative_248_1)).trans (by with_unfolding_all rfl)

theorem derivative_1262_1 : e1262.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1261_1) (congrArg (Expr.smartMul e1261) derivative_121_1)).trans (by with_unfolding_all rfl)

theorem derivative_1263_1 : e1263.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1255_1) (congrArg (Expr.smartMul e1255) derivative_147_1)).trans (by with_unfolding_all rfl)

theorem derivative_1264_1 : e1264.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_1 derivative_1263_1).trans (by with_unfolding_all rfl)

theorem derivative_1265_1 : e1265.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1264_1) (congrArg (Expr.smartMul e1264) derivative_148_1)).trans (by with_unfolding_all rfl)

theorem derivative_1266_1 : e1266.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1265_1 derivative_1265_1).trans (by with_unfolding_all rfl)

theorem derivative_1267_1 : e1267.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1266_1).trans (by with_unfolding_all rfl)

theorem derivative_1268_1 : e1268.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1267_1) (congrArg (Expr.smartMul e1267) derivative_245_1)).trans (by with_unfolding_all rfl)

theorem derivative_1269_1 : e1269.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1268_1) (congrArg (Expr.smartMul e1268) derivative_243_1)).trans (by with_unfolding_all rfl)

theorem derivative_1270_1 : e1270.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1269_1) (congrArg (Expr.smartMul e1269) derivative_183_1)).trans (by with_unfolding_all rfl)

theorem derivative_1271_1 : e1271.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1264_1) (congrArg (Expr.smartMul e1264) derivative_67_1)).trans (by with_unfolding_all rfl)

theorem derivative_1272_1 : e1272.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1271_1) (congrArg (Expr.smartMul e1271) derivative_184_1)).trans (by with_unfolding_all rfl)

theorem derivative_1273_1 : e1273.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1270_1 derivative_1272_1).trans (by with_unfolding_all rfl)

theorem derivative_1274_1 : e1274.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1257_1 derivative_1273_1).trans (by with_unfolding_all rfl)

theorem derivative_1275_1 : e1275.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1274_1) (congrArg (Expr.smartMul e1274) derivative_182_1)).trans (by with_unfolding_all rfl)

theorem derivative_1276_1 : e1276.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1268_1) (congrArg (Expr.smartMul e1268) derivative_158_1)).trans (by with_unfolding_all rfl)

theorem derivative_1277_1 : e1277.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1264_1) (congrArg (Expr.smartMul e1264) derivative_143_1)).trans (by with_unfolding_all rfl)

theorem derivative_1278_1 : e1278.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1277_1).trans (by with_unfolding_all rfl)

theorem derivative_1279_1 : e1279.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1276_1 derivative_1278_1).trans (by with_unfolding_all rfl)

theorem derivative_1280_1 : e1280.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1279_1) (congrArg (Expr.smartMul e1279) derivative_168_1)).trans (by with_unfolding_all rfl)

theorem derivative_1281_1 : e1281.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1264_1) (congrArg (Expr.smartMul e1264) derivative_158_1)).trans (by with_unfolding_all rfl)

theorem derivative_1282_1 : e1282.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1268_1) (congrArg (Expr.smartMul e1268) derivative_143_1)).trans (by with_unfolding_all rfl)

theorem derivative_1283_1 : e1283.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1281_1 derivative_1282_1).trans (by with_unfolding_all rfl)

theorem derivative_1284_1 : e1284.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1283_1) (congrArg (Expr.smartMul e1283) derivative_161_1)).trans (by with_unfolding_all rfl)

theorem derivative_1285_1 : e1285.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1284_1 derivative_1284_1).trans (by with_unfolding_all rfl)

theorem derivative_1286_1 : e1286.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1285_1).trans (by with_unfolding_all rfl)

theorem derivative_1287_1 : e1287.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1286_1) (congrArg (Expr.smartMul e1286) derivative_260_1)).trans (by with_unfolding_all rfl)

theorem derivative_1288_1 : e1288.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1287_1) (congrArg (Expr.smartMul e1287) derivative_158_1)).trans (by with_unfolding_all rfl)

theorem derivative_1289_1 : e1289.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1283_1) (congrArg (Expr.smartMul e1283) derivative_143_1)).trans (by with_unfolding_all rfl)

theorem derivative_1290_1 : e1290.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1288_1 derivative_1289_1).trans (by with_unfolding_all rfl)

theorem derivative_1291_1 : e1291.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1290_1) (congrArg (Expr.smartMul e1290) derivative_172_1)).trans (by with_unfolding_all rfl)

theorem derivative_1292_1 : e1292.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1280_1 derivative_1291_1).trans (by with_unfolding_all rfl)

theorem derivative_1293_1 : e1293.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1292_1) (congrArg (Expr.smartMul e1292) derivative_253_1)).trans (by with_unfolding_all rfl)

theorem derivative_1294_1 : e1294.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1293_1) (congrArg (Expr.smartMul e1293) derivative_179_1)).trans (by with_unfolding_all rfl)

theorem derivative_1295_1 : e1295.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1287_1) (congrArg (Expr.smartMul e1287) derivative_154_1)).trans (by with_unfolding_all rfl)

theorem derivative_1296_1 : e1296.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1268_1) (congrArg (Expr.smartMul e1268) derivative_165_1)).trans (by with_unfolding_all rfl)

theorem derivative_1297_1 : e1297.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1295_1 derivative_1296_1).trans (by with_unfolding_all rfl)

theorem derivative_1298_1 : e1298.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1297_1) (congrArg (Expr.smartMul e1297) derivative_181_1)).trans (by with_unfolding_all rfl)

theorem derivative_1299_1 : e1299.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1294_1 derivative_1298_1).trans (by with_unfolding_all rfl)

theorem derivative_1300_1 : e1300.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1299_1) (congrArg (Expr.smartMul e1299) derivative_186_1)).trans (by with_unfolding_all rfl)

theorem derivative_1301_1 : e1301.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1275_1 derivative_1300_1).trans (by with_unfolding_all rfl)

theorem derivative_1302_1 : e1302.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1290_1) (congrArg (Expr.smartMul e1290) derivative_263_1)).trans (by with_unfolding_all rfl)

theorem derivative_1303_1 : e1303.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1302_1) (congrArg (Expr.smartMul e1302) derivative_176_1)).trans (by with_unfolding_all rfl)

theorem derivative_1304_1 : e1304.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1283_1) (congrArg (Expr.smartMul e1283) derivative_158_1)).trans (by with_unfolding_all rfl)

theorem derivative_1305_1 : e1305.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1287_1) (congrArg (Expr.smartMul e1287) derivative_143_1)).trans (by with_unfolding_all rfl)

theorem derivative_1306_1 : e1306.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1305_1).trans (by with_unfolding_all rfl)

theorem derivative_1307_1 : e1307.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1304_1 derivative_1306_1).trans (by with_unfolding_all rfl)

theorem derivative_1308_1 : e1308.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1307_1) (congrArg (Expr.smartMul e1307) derivative_177_1)).trans (by with_unfolding_all rfl)

theorem derivative_1309_1 : e1309.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1303_1 derivative_1308_1).trans (by with_unfolding_all rfl)

theorem derivative_1310_1 : e1310.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1309_1) (congrArg (Expr.smartMul e1309) derivative_188_1)).trans (by with_unfolding_all rfl)

theorem derivative_1311_1 : e1311.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1301_1 derivative_1310_1).trans (by with_unfolding_all rfl)

theorem derivative_194_2 : e194.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_2).trans (by with_unfolding_all rfl)

theorem derivative_1143_2 : e1143.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_2) (congrArg (Expr.smartMul e2) derivative_194_2)).trans (by with_unfolding_all rfl)

theorem derivative_191_2 : e191.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_2) (congrArg (Expr.smartMul e6) derivative_6_2)).trans (by with_unfolding_all rfl)

theorem derivative_192_2 : e192.diff ⟨2, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_2).trans (by with_unfolding_all rfl)

theorem derivative_193_2 : e193.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_2).trans (by with_unfolding_all rfl)

theorem derivative_1144_2 : e1144.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1143_2) (congrArg (Expr.smartMul e1143) derivative_193_2)).trans (by with_unfolding_all rfl)

theorem derivative_1145_2 : e1145.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1144_2) (congrArg (Expr.smartMul e1144) derivative_5_2)).trans (by with_unfolding_all rfl)

theorem derivative_1146_2 : e1146.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_2) (congrArg (Expr.smartMul e2) derivative_6_2)).trans (by with_unfolding_all rfl)

theorem derivative_1147_2 : e1147.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1146_2) (congrArg (Expr.smartMul e1146) derivative_7_2)).trans (by with_unfolding_all rfl)

theorem derivative_1148_2 : e1148.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1145_2 derivative_1147_2).trans (by with_unfolding_all rfl)

theorem derivative_1149_2 : e1149.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1148_2) (congrArg (Expr.smartMul e1148) derivative_10_2)).trans (by with_unfolding_all rfl)

theorem derivative_1150_2 : e1150.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1148_2) (congrArg (Expr.smartMul e1148) derivative_8_2)).trans (by with_unfolding_all rfl)

theorem derivative_1151_2 : e1151.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1150_2 derivative_1150_2).trans (by with_unfolding_all rfl)

theorem derivative_203_2 : e203.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_2) (congrArg (Expr.smartMul e30) derivative_13_2)).trans (by with_unfolding_all rfl)

theorem derivative_204_2 : e204.diff ⟨2, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_2).trans (by with_unfolding_all rfl)

theorem derivative_1152_2 : e1152.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1151_2) (congrArg (Expr.smartMul e1151) derivative_204_2)).trans (by with_unfolding_all rfl)

theorem derivative_200_2 : e200.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_2) (congrArg (Expr.smartMul e30) derivative_30_2)).trans (by with_unfolding_all rfl)

theorem derivative_201_2 : e201.diff ⟨2, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_2).trans (by with_unfolding_all rfl)

theorem derivative_202_2 : e202.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_2).trans (by with_unfolding_all rfl)

theorem derivative_1153_2 : e1153.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1152_2) (congrArg (Expr.smartMul e1152) derivative_202_2)).trans (by with_unfolding_all rfl)

theorem derivative_1154_2 : e1154.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1153_2) (congrArg (Expr.smartMul e1153) derivative_8_2)).trans (by with_unfolding_all rfl)

theorem derivative_1155_2 : e1155.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1148_2) (congrArg (Expr.smartMul e1148) derivative_31_2)).trans (by with_unfolding_all rfl)

theorem derivative_1156_2 : e1156.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_2 derivative_1155_2).trans (by with_unfolding_all rfl)

theorem derivative_1157_2 : e1157.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1156_2) (congrArg (Expr.smartMul e1156) derivative_32_2)).trans (by with_unfolding_all rfl)

theorem derivative_1158_2 : e1158.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1157_2 derivative_1157_2).trans (by with_unfolding_all rfl)

theorem derivative_1159_2 : e1159.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1158_2).trans (by with_unfolding_all rfl)

theorem derivative_1160_2 : e1160.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1159_2) (congrArg (Expr.smartMul e1159) derivative_199_2)).trans (by with_unfolding_all rfl)

theorem derivative_1161_2 : e1161.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1160_2) (congrArg (Expr.smartMul e1160) derivative_197_2)).trans (by with_unfolding_all rfl)

theorem derivative_1162_2 : e1162.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1161_2) (congrArg (Expr.smartMul e1161) derivative_68_2)).trans (by with_unfolding_all rfl)

theorem derivative_1163_2 : e1163.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1156_2) (congrArg (Expr.smartMul e1156) derivative_67_2)).trans (by with_unfolding_all rfl)

theorem derivative_1164_2 : e1164.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1163_2) (congrArg (Expr.smartMul e1163) derivative_69_2)).trans (by with_unfolding_all rfl)

theorem derivative_1165_2 : e1165.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1162_2 derivative_1164_2).trans (by with_unfolding_all rfl)

theorem derivative_1166_2 : e1166.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1149_2 derivative_1165_2).trans (by with_unfolding_all rfl)

theorem derivative_1167_2 : e1167.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1166_2) (congrArg (Expr.smartMul e1166) derivative_66_2)).trans (by with_unfolding_all rfl)

theorem derivative_1168_2 : e1168.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1160_2) (congrArg (Expr.smartMul e1160) derivative_42_2)).trans (by with_unfolding_all rfl)

theorem derivative_1169_2 : e1169.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1156_2) (congrArg (Expr.smartMul e1156) derivative_26_2)).trans (by with_unfolding_all rfl)

theorem derivative_1170_2 : e1170.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1169_2).trans (by with_unfolding_all rfl)

theorem derivative_1171_2 : e1171.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1168_2 derivative_1170_2).trans (by with_unfolding_all rfl)

theorem derivative_1172_2 : e1172.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1171_2) (congrArg (Expr.smartMul e1171) derivative_52_2)).trans (by with_unfolding_all rfl)

theorem derivative_1173_2 : e1173.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1156_2) (congrArg (Expr.smartMul e1156) derivative_42_2)).trans (by with_unfolding_all rfl)

theorem derivative_1174_2 : e1174.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1160_2) (congrArg (Expr.smartMul e1160) derivative_26_2)).trans (by with_unfolding_all rfl)

theorem derivative_1175_2 : e1175.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_2 derivative_1174_2).trans (by with_unfolding_all rfl)

theorem derivative_1176_2 : e1176.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1175_2) (congrArg (Expr.smartMul e1175) derivative_45_2)).trans (by with_unfolding_all rfl)

theorem derivative_1177_2 : e1177.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1176_2 derivative_1176_2).trans (by with_unfolding_all rfl)

theorem derivative_1178_2 : e1178.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1177_2).trans (by with_unfolding_all rfl)

theorem derivative_1179_2 : e1179.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e214) derivative_1178_2) (congrArg (Expr.smartMul e1178) derivative_214_2)).trans (by with_unfolding_all rfl)

theorem derivative_1180_2 : e1180.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1179_2) (congrArg (Expr.smartMul e1179) derivative_42_2)).trans (by with_unfolding_all rfl)

theorem derivative_1181_2 : e1181.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1175_2) (congrArg (Expr.smartMul e1175) derivative_26_2)).trans (by with_unfolding_all rfl)

theorem derivative_1182_2 : e1182.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1180_2 derivative_1181_2).trans (by with_unfolding_all rfl)

theorem derivative_1183_2 : e1183.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1182_2) (congrArg (Expr.smartMul e1182) derivative_56_2)).trans (by with_unfolding_all rfl)

theorem derivative_1184_2 : e1184.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1172_2 derivative_1183_2).trans (by with_unfolding_all rfl)

theorem derivative_1185_2 : e1185.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1184_2) (congrArg (Expr.smartMul e1184) derivative_207_2)).trans (by with_unfolding_all rfl)

theorem derivative_1186_2 : e1186.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1185_2) (congrArg (Expr.smartMul e1185) derivative_63_2)).trans (by with_unfolding_all rfl)

theorem derivative_1187_2 : e1187.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1179_2) (congrArg (Expr.smartMul e1179) derivative_38_2)).trans (by with_unfolding_all rfl)

theorem derivative_1188_2 : e1188.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1160_2) (congrArg (Expr.smartMul e1160) derivative_49_2)).trans (by with_unfolding_all rfl)

theorem derivative_1189_2 : e1189.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1187_2 derivative_1188_2).trans (by with_unfolding_all rfl)

theorem derivative_1190_2 : e1190.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1189_2) (congrArg (Expr.smartMul e1189) derivative_65_2)).trans (by with_unfolding_all rfl)

theorem derivative_1191_2 : e1191.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1186_2 derivative_1190_2).trans (by with_unfolding_all rfl)

theorem derivative_1192_2 : e1192.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1191_2) (congrArg (Expr.smartMul e1191) derivative_71_2)).trans (by with_unfolding_all rfl)

theorem derivative_1193_2 : e1193.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1167_2 derivative_1192_2).trans (by with_unfolding_all rfl)

theorem derivative_1194_2 : e1194.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e217) derivative_1182_2) (congrArg (Expr.smartMul e1182) derivative_217_2)).trans (by with_unfolding_all rfl)

theorem derivative_1195_2 : e1195.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1194_2) (congrArg (Expr.smartMul e1194) derivative_60_2)).trans (by with_unfolding_all rfl)

theorem derivative_1196_2 : e1196.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1175_2) (congrArg (Expr.smartMul e1175) derivative_42_2)).trans (by with_unfolding_all rfl)

theorem derivative_1197_2 : e1197.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1179_2) (congrArg (Expr.smartMul e1179) derivative_26_2)).trans (by with_unfolding_all rfl)

theorem derivative_1198_2 : e1198.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1197_2).trans (by with_unfolding_all rfl)

theorem derivative_1199_2 : e1199.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1196_2 derivative_1198_2).trans (by with_unfolding_all rfl)

theorem derivative_1200_2 : e1200.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1199_2) (congrArg (Expr.smartMul e1199) derivative_61_2)).trans (by with_unfolding_all rfl)

theorem derivative_1201_2 : e1201.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1195_2 derivative_1200_2).trans (by with_unfolding_all rfl)

theorem derivative_1202_2 : e1202.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1201_2) (congrArg (Expr.smartMul e1201) derivative_73_2)).trans (by with_unfolding_all rfl)

theorem derivative_1203_2 : e1203.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_2 derivative_1202_2).trans (by with_unfolding_all rfl)

theorem derivative_1204_2 : e1204.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1201_2) (congrArg (Expr.smartMul e1201) derivative_62_2)).trans (by with_unfolding_all rfl)

theorem derivative_1205_2 : e1205.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1204_2 derivative_1204_2).trans (by with_unfolding_all rfl)

theorem derivative_1206_2 : e1206.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1205_2) (congrArg (Expr.smartMul e1205) derivative_227_2)).trans (by with_unfolding_all rfl)

theorem derivative_1207_2 : e1207.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e225) derivative_1206_2) (congrArg (Expr.smartMul e1206) derivative_225_2)).trans (by with_unfolding_all rfl)

theorem derivative_1208_2 : e1208.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1207_2) (congrArg (Expr.smartMul e1207) derivative_62_2)).trans (by with_unfolding_all rfl)

theorem derivative_1209_2 : e1209.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1201_2) (congrArg (Expr.smartMul e1201) derivative_90_2)).trans (by with_unfolding_all rfl)

theorem derivative_1210_2 : e1210.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_2 derivative_1209_2).trans (by with_unfolding_all rfl)

theorem derivative_1211_2 : e1211.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1210_2) (congrArg (Expr.smartMul e1210) derivative_91_2)).trans (by with_unfolding_all rfl)

theorem derivative_1212_2 : e1212.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1211_2 derivative_1211_2).trans (by with_unfolding_all rfl)

theorem derivative_1213_2 : e1213.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1212_2).trans (by with_unfolding_all rfl)

theorem derivative_1214_2 : e1214.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e222) derivative_1213_2) (congrArg (Expr.smartMul e1213) derivative_222_2)).trans (by with_unfolding_all rfl)

theorem derivative_1215_2 : e1215.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e220) derivative_1214_2) (congrArg (Expr.smartMul e1214) derivative_220_2)).trans (by with_unfolding_all rfl)

theorem derivative_1216_2 : e1216.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1215_2) (congrArg (Expr.smartMul e1215) derivative_126_2)).trans (by with_unfolding_all rfl)

theorem derivative_1217_2 : e1217.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1210_2) (congrArg (Expr.smartMul e1210) derivative_67_2)).trans (by with_unfolding_all rfl)

theorem derivative_1218_2 : e1218.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1217_2) (congrArg (Expr.smartMul e1217) derivative_127_2)).trans (by with_unfolding_all rfl)

theorem derivative_1219_2 : e1219.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1216_2 derivative_1218_2).trans (by with_unfolding_all rfl)

theorem derivative_1220_2 : e1220.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1203_2 derivative_1219_2).trans (by with_unfolding_all rfl)

theorem derivative_1221_2 : e1221.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1220_2) (congrArg (Expr.smartMul e1220) derivative_125_2)).trans (by with_unfolding_all rfl)

theorem derivative_1222_2 : e1222.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1214_2) (congrArg (Expr.smartMul e1214) derivative_101_2)).trans (by with_unfolding_all rfl)

theorem derivative_1223_2 : e1223.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1210_2) (congrArg (Expr.smartMul e1210) derivative_86_2)).trans (by with_unfolding_all rfl)

theorem derivative_1224_2 : e1224.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1223_2).trans (by with_unfolding_all rfl)

theorem derivative_1225_2 : e1225.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1222_2 derivative_1224_2).trans (by with_unfolding_all rfl)

theorem derivative_1226_2 : e1226.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1225_2) (congrArg (Expr.smartMul e1225) derivative_111_2)).trans (by with_unfolding_all rfl)

theorem derivative_1227_2 : e1227.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1210_2) (congrArg (Expr.smartMul e1210) derivative_101_2)).trans (by with_unfolding_all rfl)

theorem derivative_1228_2 : e1228.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1214_2) (congrArg (Expr.smartMul e1214) derivative_86_2)).trans (by with_unfolding_all rfl)

theorem derivative_1229_2 : e1229.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_2 derivative_1228_2).trans (by with_unfolding_all rfl)

theorem derivative_1230_2 : e1230.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1229_2) (congrArg (Expr.smartMul e1229) derivative_104_2)).trans (by with_unfolding_all rfl)

theorem derivative_1231_2 : e1231.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1230_2 derivative_1230_2).trans (by with_unfolding_all rfl)

theorem derivative_1232_2 : e1232.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1231_2).trans (by with_unfolding_all rfl)

theorem derivative_1233_2 : e1233.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e237) derivative_1232_2) (congrArg (Expr.smartMul e1232) derivative_237_2)).trans (by with_unfolding_all rfl)

theorem derivative_1234_2 : e1234.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1233_2) (congrArg (Expr.smartMul e1233) derivative_101_2)).trans (by with_unfolding_all rfl)

theorem derivative_1235_2 : e1235.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1229_2) (congrArg (Expr.smartMul e1229) derivative_86_2)).trans (by with_unfolding_all rfl)

theorem derivative_1236_2 : e1236.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1234_2 derivative_1235_2).trans (by with_unfolding_all rfl)

theorem derivative_1237_2 : e1237.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1236_2) (congrArg (Expr.smartMul e1236) derivative_115_2)).trans (by with_unfolding_all rfl)

theorem derivative_1238_2 : e1238.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1226_2 derivative_1237_2).trans (by with_unfolding_all rfl)

theorem derivative_1239_2 : e1239.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e230) derivative_1238_2) (congrArg (Expr.smartMul e1238) derivative_230_2)).trans (by with_unfolding_all rfl)

theorem derivative_1240_2 : e1240.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1239_2) (congrArg (Expr.smartMul e1239) derivative_122_2)).trans (by with_unfolding_all rfl)

theorem derivative_1241_2 : e1241.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1233_2) (congrArg (Expr.smartMul e1233) derivative_97_2)).trans (by with_unfolding_all rfl)

theorem derivative_1242_2 : e1242.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1214_2) (congrArg (Expr.smartMul e1214) derivative_108_2)).trans (by with_unfolding_all rfl)

theorem derivative_1243_2 : e1243.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1241_2 derivative_1242_2).trans (by with_unfolding_all rfl)

theorem derivative_1244_2 : e1244.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1243_2) (congrArg (Expr.smartMul e1243) derivative_124_2)).trans (by with_unfolding_all rfl)

theorem derivative_1245_2 : e1245.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1240_2 derivative_1244_2).trans (by with_unfolding_all rfl)

theorem derivative_1246_2 : e1246.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1245_2) (congrArg (Expr.smartMul e1245) derivative_129_2)).trans (by with_unfolding_all rfl)

theorem derivative_1247_2 : e1247.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1221_2 derivative_1246_2).trans (by with_unfolding_all rfl)

theorem derivative_1248_2 : e1248.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e240) derivative_1236_2) (congrArg (Expr.smartMul e1236) derivative_240_2)).trans (by with_unfolding_all rfl)

theorem derivative_1249_2 : e1249.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1248_2) (congrArg (Expr.smartMul e1248) derivative_119_2)).trans (by with_unfolding_all rfl)

theorem derivative_1250_2 : e1250.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1229_2) (congrArg (Expr.smartMul e1229) derivative_101_2)).trans (by with_unfolding_all rfl)

theorem derivative_1251_2 : e1251.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1233_2) (congrArg (Expr.smartMul e1233) derivative_86_2)).trans (by with_unfolding_all rfl)

theorem derivative_1252_2 : e1252.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1251_2).trans (by with_unfolding_all rfl)

theorem derivative_1253_2 : e1253.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1250_2 derivative_1252_2).trans (by with_unfolding_all rfl)

theorem derivative_1254_2 : e1254.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1253_2) (congrArg (Expr.smartMul e1253) derivative_120_2)).trans (by with_unfolding_all rfl)

theorem derivative_1255_2 : e1255.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1249_2 derivative_1254_2).trans (by with_unfolding_all rfl)

theorem derivative_1256_2 : e1256.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1255_2) (congrArg (Expr.smartMul e1255) derivative_73_2)).trans (by with_unfolding_all rfl)

theorem derivative_1257_2 : e1257.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_2 derivative_1256_2).trans (by with_unfolding_all rfl)

theorem derivative_1258_2 : e1258.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1255_2) (congrArg (Expr.smartMul e1255) derivative_121_2)).trans (by with_unfolding_all rfl)

theorem derivative_1259_2 : e1259.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1258_2 derivative_1258_2).trans (by with_unfolding_all rfl)

theorem derivative_1260_2 : e1260.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e250) derivative_1259_2) (congrArg (Expr.smartMul e1259) derivative_250_2)).trans (by with_unfolding_all rfl)

theorem derivative_1261_2 : e1261.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1260_2) (congrArg (Expr.smartMul e1260) derivative_248_2)).trans (by with_unfolding_all rfl)

theorem derivative_1262_2 : e1262.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1261_2) (congrArg (Expr.smartMul e1261) derivative_121_2)).trans (by with_unfolding_all rfl)

theorem derivative_1263_2 : e1263.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1255_2) (congrArg (Expr.smartMul e1255) derivative_147_2)).trans (by with_unfolding_all rfl)

theorem derivative_1264_2 : e1264.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_2 derivative_1263_2).trans (by with_unfolding_all rfl)

theorem derivative_1265_2 : e1265.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1264_2) (congrArg (Expr.smartMul e1264) derivative_148_2)).trans (by with_unfolding_all rfl)

theorem derivative_1266_2 : e1266.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1265_2 derivative_1265_2).trans (by with_unfolding_all rfl)

theorem derivative_1267_2 : e1267.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1266_2).trans (by with_unfolding_all rfl)

theorem derivative_1268_2 : e1268.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1267_2) (congrArg (Expr.smartMul e1267) derivative_245_2)).trans (by with_unfolding_all rfl)

theorem derivative_1269_2 : e1269.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1268_2) (congrArg (Expr.smartMul e1268) derivative_243_2)).trans (by with_unfolding_all rfl)

theorem derivative_1270_2 : e1270.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1269_2) (congrArg (Expr.smartMul e1269) derivative_183_2)).trans (by with_unfolding_all rfl)

theorem derivative_1271_2 : e1271.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1264_2) (congrArg (Expr.smartMul e1264) derivative_67_2)).trans (by with_unfolding_all rfl)

theorem derivative_1272_2 : e1272.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1271_2) (congrArg (Expr.smartMul e1271) derivative_184_2)).trans (by with_unfolding_all rfl)

theorem derivative_1273_2 : e1273.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1270_2 derivative_1272_2).trans (by with_unfolding_all rfl)

theorem derivative_1274_2 : e1274.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1257_2 derivative_1273_2).trans (by with_unfolding_all rfl)

theorem derivative_1275_2 : e1275.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1274_2) (congrArg (Expr.smartMul e1274) derivative_182_2)).trans (by with_unfolding_all rfl)

theorem derivative_1276_2 : e1276.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1268_2) (congrArg (Expr.smartMul e1268) derivative_158_2)).trans (by with_unfolding_all rfl)

theorem derivative_1277_2 : e1277.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1264_2) (congrArg (Expr.smartMul e1264) derivative_143_2)).trans (by with_unfolding_all rfl)

theorem derivative_1278_2 : e1278.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1277_2).trans (by with_unfolding_all rfl)

theorem derivative_1279_2 : e1279.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1276_2 derivative_1278_2).trans (by with_unfolding_all rfl)

theorem derivative_1280_2 : e1280.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1279_2) (congrArg (Expr.smartMul e1279) derivative_168_2)).trans (by with_unfolding_all rfl)

theorem derivative_1281_2 : e1281.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1264_2) (congrArg (Expr.smartMul e1264) derivative_158_2)).trans (by with_unfolding_all rfl)

theorem derivative_1282_2 : e1282.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1268_2) (congrArg (Expr.smartMul e1268) derivative_143_2)).trans (by with_unfolding_all rfl)

theorem derivative_1283_2 : e1283.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1281_2 derivative_1282_2).trans (by with_unfolding_all rfl)

theorem derivative_1284_2 : e1284.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1283_2) (congrArg (Expr.smartMul e1283) derivative_161_2)).trans (by with_unfolding_all rfl)

theorem derivative_1285_2 : e1285.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1284_2 derivative_1284_2).trans (by with_unfolding_all rfl)

theorem derivative_1286_2 : e1286.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1285_2).trans (by with_unfolding_all rfl)

theorem derivative_1287_2 : e1287.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1286_2) (congrArg (Expr.smartMul e1286) derivative_260_2)).trans (by with_unfolding_all rfl)

theorem derivative_1288_2 : e1288.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1287_2) (congrArg (Expr.smartMul e1287) derivative_158_2)).trans (by with_unfolding_all rfl)

theorem derivative_1289_2 : e1289.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1283_2) (congrArg (Expr.smartMul e1283) derivative_143_2)).trans (by with_unfolding_all rfl)

theorem derivative_1290_2 : e1290.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1288_2 derivative_1289_2).trans (by with_unfolding_all rfl)

theorem derivative_1291_2 : e1291.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1290_2) (congrArg (Expr.smartMul e1290) derivative_172_2)).trans (by with_unfolding_all rfl)

theorem derivative_1292_2 : e1292.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1280_2 derivative_1291_2).trans (by with_unfolding_all rfl)

theorem derivative_1293_2 : e1293.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1292_2) (congrArg (Expr.smartMul e1292) derivative_253_2)).trans (by with_unfolding_all rfl)

theorem derivative_1294_2 : e1294.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1293_2) (congrArg (Expr.smartMul e1293) derivative_179_2)).trans (by with_unfolding_all rfl)

theorem derivative_1295_2 : e1295.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1287_2) (congrArg (Expr.smartMul e1287) derivative_154_2)).trans (by with_unfolding_all rfl)

theorem derivative_1296_2 : e1296.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1268_2) (congrArg (Expr.smartMul e1268) derivative_165_2)).trans (by with_unfolding_all rfl)

theorem derivative_1297_2 : e1297.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1295_2 derivative_1296_2).trans (by with_unfolding_all rfl)

theorem derivative_1298_2 : e1298.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1297_2) (congrArg (Expr.smartMul e1297) derivative_181_2)).trans (by with_unfolding_all rfl)

theorem derivative_1299_2 : e1299.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1294_2 derivative_1298_2).trans (by with_unfolding_all rfl)

theorem derivative_1300_2 : e1300.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1299_2) (congrArg (Expr.smartMul e1299) derivative_186_2)).trans (by with_unfolding_all rfl)

theorem derivative_1301_2 : e1301.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1275_2 derivative_1300_2).trans (by with_unfolding_all rfl)

theorem derivative_1302_2 : e1302.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1290_2) (congrArg (Expr.smartMul e1290) derivative_263_2)).trans (by with_unfolding_all rfl)

theorem derivative_1303_2 : e1303.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1302_2) (congrArg (Expr.smartMul e1302) derivative_176_2)).trans (by with_unfolding_all rfl)

theorem derivative_1304_2 : e1304.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1283_2) (congrArg (Expr.smartMul e1283) derivative_158_2)).trans (by with_unfolding_all rfl)

theorem derivative_1305_2 : e1305.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1287_2) (congrArg (Expr.smartMul e1287) derivative_143_2)).trans (by with_unfolding_all rfl)

theorem derivative_1306_2 : e1306.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1305_2).trans (by with_unfolding_all rfl)

theorem derivative_1307_2 : e1307.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1304_2 derivative_1306_2).trans (by with_unfolding_all rfl)

theorem derivative_1308_2 : e1308.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1307_2) (congrArg (Expr.smartMul e1307) derivative_177_2)).trans (by with_unfolding_all rfl)

theorem derivative_1309_2 : e1309.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1303_2 derivative_1308_2).trans (by with_unfolding_all rfl)

theorem derivative_1310_2 : e1310.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1309_2) (congrArg (Expr.smartMul e1309) derivative_188_2)).trans (by with_unfolding_all rfl)

theorem derivative_1311_2 : e1311.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1301_2 derivative_1310_2).trans (by with_unfolding_all rfl)

theorem derivative_194_3 : e194.diff ⟨3, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_3).trans (by with_unfolding_all rfl)

theorem derivative_1143_3 : e1143.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_3) (congrArg (Expr.smartMul e2) derivative_194_3)).trans (by with_unfolding_all rfl)

theorem derivative_191_3 : e191.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_3) (congrArg (Expr.smartMul e6) derivative_6_3)).trans (by with_unfolding_all rfl)

theorem derivative_192_3 : e192.diff ⟨3, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_3).trans (by with_unfolding_all rfl)

theorem derivative_193_3 : e193.diff ⟨3, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_3).trans (by with_unfolding_all rfl)

theorem derivative_1144_3 : e1144.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1143_3) (congrArg (Expr.smartMul e1143) derivative_193_3)).trans (by with_unfolding_all rfl)

theorem derivative_1145_3 : e1145.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1144_3) (congrArg (Expr.smartMul e1144) derivative_5_3)).trans (by with_unfolding_all rfl)

theorem derivative_1146_3 : e1146.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_3) (congrArg (Expr.smartMul e2) derivative_6_3)).trans (by with_unfolding_all rfl)

theorem derivative_1147_3 : e1147.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1146_3) (congrArg (Expr.smartMul e1146) derivative_7_3)).trans (by with_unfolding_all rfl)

theorem derivative_1148_3 : e1148.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1145_3 derivative_1147_3).trans (by with_unfolding_all rfl)

theorem derivative_1149_3 : e1149.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1148_3) (congrArg (Expr.smartMul e1148) derivative_10_3)).trans (by with_unfolding_all rfl)

theorem derivative_1150_3 : e1150.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1148_3) (congrArg (Expr.smartMul e1148) derivative_8_3)).trans (by with_unfolding_all rfl)

theorem derivative_1151_3 : e1151.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1150_3 derivative_1150_3).trans (by with_unfolding_all rfl)

theorem derivative_203_3 : e203.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_3) (congrArg (Expr.smartMul e30) derivative_13_3)).trans (by with_unfolding_all rfl)

theorem derivative_204_3 : e204.diff ⟨3, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_3).trans (by with_unfolding_all rfl)

theorem derivative_1152_3 : e1152.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1151_3) (congrArg (Expr.smartMul e1151) derivative_204_3)).trans (by with_unfolding_all rfl)

theorem derivative_200_3 : e200.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_3) (congrArg (Expr.smartMul e30) derivative_30_3)).trans (by with_unfolding_all rfl)

theorem derivative_201_3 : e201.diff ⟨3, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_3).trans (by with_unfolding_all rfl)

theorem derivative_202_3 : e202.diff ⟨3, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_3).trans (by with_unfolding_all rfl)

theorem derivative_1153_3 : e1153.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1152_3) (congrArg (Expr.smartMul e1152) derivative_202_3)).trans (by with_unfolding_all rfl)

theorem derivative_1154_3 : e1154.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1153_3) (congrArg (Expr.smartMul e1153) derivative_8_3)).trans (by with_unfolding_all rfl)

theorem derivative_1155_3 : e1155.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1148_3) (congrArg (Expr.smartMul e1148) derivative_31_3)).trans (by with_unfolding_all rfl)

theorem derivative_1156_3 : e1156.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_3 derivative_1155_3).trans (by with_unfolding_all rfl)

theorem derivative_1157_3 : e1157.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1156_3) (congrArg (Expr.smartMul e1156) derivative_32_3)).trans (by with_unfolding_all rfl)

theorem derivative_1158_3 : e1158.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1157_3 derivative_1157_3).trans (by with_unfolding_all rfl)

theorem derivative_1159_3 : e1159.diff ⟨3, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1158_3).trans (by with_unfolding_all rfl)

theorem derivative_1160_3 : e1160.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1159_3) (congrArg (Expr.smartMul e1159) derivative_199_3)).trans (by with_unfolding_all rfl)

theorem derivative_1161_3 : e1161.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1160_3) (congrArg (Expr.smartMul e1160) derivative_197_3)).trans (by with_unfolding_all rfl)

theorem derivative_1162_3 : e1162.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1161_3) (congrArg (Expr.smartMul e1161) derivative_68_3)).trans (by with_unfolding_all rfl)

theorem derivative_1163_3 : e1163.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1156_3) (congrArg (Expr.smartMul e1156) derivative_67_3)).trans (by with_unfolding_all rfl)

theorem derivative_1164_3 : e1164.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1163_3) (congrArg (Expr.smartMul e1163) derivative_69_3)).trans (by with_unfolding_all rfl)

theorem derivative_1165_3 : e1165.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1162_3 derivative_1164_3).trans (by with_unfolding_all rfl)

theorem derivative_1166_3 : e1166.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1149_3 derivative_1165_3).trans (by with_unfolding_all rfl)

theorem derivative_1167_3 : e1167.diff ⟨3, by decide⟩ = e13499 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1166_3) (congrArg (Expr.smartMul e1166) derivative_66_3)).trans (by with_unfolding_all rfl)

theorem derivative_1168_3 : e1168.diff ⟨3, by decide⟩ = e13500 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1160_3) (congrArg (Expr.smartMul e1160) derivative_42_3)).trans (by with_unfolding_all rfl)

theorem derivative_1169_3 : e1169.diff ⟨3, by decide⟩ = e13501 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1156_3) (congrArg (Expr.smartMul e1156) derivative_26_3)).trans (by with_unfolding_all rfl)

theorem derivative_1170_3 : e1170.diff ⟨3, by decide⟩ = e13502 := (congrArg Expr.smartNeg derivative_1169_3).trans (by with_unfolding_all rfl)

theorem derivative_1171_3 : e1171.diff ⟨3, by decide⟩ = e13503 := (congrArg₂ Expr.smartAdd derivative_1168_3 derivative_1170_3).trans (by with_unfolding_all rfl)

theorem derivative_1172_3 : e1172.diff ⟨3, by decide⟩ = e13506 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1171_3) (congrArg (Expr.smartMul e1171) derivative_52_3)).trans (by with_unfolding_all rfl)

theorem derivative_1173_3 : e1173.diff ⟨3, by decide⟩ = e13507 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1156_3) (congrArg (Expr.smartMul e1156) derivative_42_3)).trans (by with_unfolding_all rfl)

theorem derivative_1174_3 : e1174.diff ⟨3, by decide⟩ = e13508 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1160_3) (congrArg (Expr.smartMul e1160) derivative_26_3)).trans (by with_unfolding_all rfl)

theorem derivative_1175_3 : e1175.diff ⟨3, by decide⟩ = e13509 := (congrArg₂ Expr.smartAdd derivative_1173_3 derivative_1174_3).trans (by with_unfolding_all rfl)

theorem derivative_1176_3 : e1176.diff ⟨3, by decide⟩ = e13512 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1175_3) (congrArg (Expr.smartMul e1175) derivative_45_3)).trans (by with_unfolding_all rfl)

theorem derivative_1177_3 : e1177.diff ⟨3, by decide⟩ = e13513 := (congrArg₂ Expr.smartAdd derivative_1176_3 derivative_1176_3).trans (by with_unfolding_all rfl)

theorem derivative_1178_3 : e1178.diff ⟨3, by decide⟩ = e13514 := (congrArg Expr.smartNeg derivative_1177_3).trans (by with_unfolding_all rfl)

theorem derivative_1179_3 : e1179.diff ⟨3, by decide⟩ = e13517 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e214) derivative_1178_3) (congrArg (Expr.smartMul e1178) derivative_214_3)).trans (by with_unfolding_all rfl)

theorem derivative_1180_3 : e1180.diff ⟨3, by decide⟩ = e13520 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1179_3) (congrArg (Expr.smartMul e1179) derivative_42_3)).trans (by with_unfolding_all rfl)

theorem derivative_1181_3 : e1181.diff ⟨3, by decide⟩ = e13523 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1175_3) (congrArg (Expr.smartMul e1175) derivative_26_3)).trans (by with_unfolding_all rfl)

theorem derivative_1182_3 : e1182.diff ⟨3, by decide⟩ = e13524 := (congrArg₂ Expr.smartAdd derivative_1180_3 derivative_1181_3).trans (by with_unfolding_all rfl)

theorem derivative_1183_3 : e1183.diff ⟨3, by decide⟩ = e13527 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1182_3) (congrArg (Expr.smartMul e1182) derivative_56_3)).trans (by with_unfolding_all rfl)

theorem derivative_1184_3 : e1184.diff ⟨3, by decide⟩ = e13528 := (congrArg₂ Expr.smartAdd derivative_1172_3 derivative_1183_3).trans (by with_unfolding_all rfl)

theorem derivative_1185_3 : e1185.diff ⟨3, by decide⟩ = e13531 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1184_3) (congrArg (Expr.smartMul e1184) derivative_207_3)).trans (by with_unfolding_all rfl)

theorem derivative_1186_3 : e1186.diff ⟨3, by decide⟩ = e13534 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1185_3) (congrArg (Expr.smartMul e1185) derivative_63_3)).trans (by with_unfolding_all rfl)

theorem derivative_1187_3 : e1187.diff ⟨3, by decide⟩ = e13535 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1179_3) (congrArg (Expr.smartMul e1179) derivative_38_3)).trans (by with_unfolding_all rfl)

theorem derivative_1188_3 : e1188.diff ⟨3, by decide⟩ = e13536 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1160_3) (congrArg (Expr.smartMul e1160) derivative_49_3)).trans (by with_unfolding_all rfl)

theorem derivative_1189_3 : e1189.diff ⟨3, by decide⟩ = e13537 := (congrArg₂ Expr.smartAdd derivative_1187_3 derivative_1188_3).trans (by with_unfolding_all rfl)

theorem derivative_1190_3 : e1190.diff ⟨3, by decide⟩ = e13540 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1189_3) (congrArg (Expr.smartMul e1189) derivative_65_3)).trans (by with_unfolding_all rfl)

theorem derivative_1191_3 : e1191.diff ⟨3, by decide⟩ = e13541 := (congrArg₂ Expr.smartAdd derivative_1186_3 derivative_1190_3).trans (by with_unfolding_all rfl)

theorem derivative_1192_3 : e1192.diff ⟨3, by decide⟩ = e13542 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1191_3) (congrArg (Expr.smartMul e1191) derivative_71_3)).trans (by with_unfolding_all rfl)

theorem derivative_1193_3 : e1193.diff ⟨3, by decide⟩ = e13543 := (congrArg₂ Expr.smartAdd derivative_1167_3 derivative_1192_3).trans (by with_unfolding_all rfl)

theorem derivative_1194_3 : e1194.diff ⟨3, by decide⟩ = e13546 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e217) derivative_1182_3) (congrArg (Expr.smartMul e1182) derivative_217_3)).trans (by with_unfolding_all rfl)

theorem derivative_1195_3 : e1195.diff ⟨3, by decide⟩ = e13549 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1194_3) (congrArg (Expr.smartMul e1194) derivative_60_3)).trans (by with_unfolding_all rfl)

theorem derivative_1196_3 : e1196.diff ⟨3, by decide⟩ = e13552 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1175_3) (congrArg (Expr.smartMul e1175) derivative_42_3)).trans (by with_unfolding_all rfl)

theorem derivative_1197_3 : e1197.diff ⟨3, by decide⟩ = e13555 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1179_3) (congrArg (Expr.smartMul e1179) derivative_26_3)).trans (by with_unfolding_all rfl)

theorem derivative_1198_3 : e1198.diff ⟨3, by decide⟩ = e13556 := (congrArg Expr.smartNeg derivative_1197_3).trans (by with_unfolding_all rfl)

theorem derivative_1199_3 : e1199.diff ⟨3, by decide⟩ = e13557 := (congrArg₂ Expr.smartAdd derivative_1196_3 derivative_1198_3).trans (by with_unfolding_all rfl)

theorem derivative_1200_3 : e1200.diff ⟨3, by decide⟩ = e13560 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1199_3) (congrArg (Expr.smartMul e1199) derivative_61_3)).trans (by with_unfolding_all rfl)

theorem derivative_1201_3 : e1201.diff ⟨3, by decide⟩ = e13561 := (congrArg₂ Expr.smartAdd derivative_1195_3 derivative_1200_3).trans (by with_unfolding_all rfl)

theorem derivative_1202_3 : e1202.diff ⟨3, by decide⟩ = e13562 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1201_3) (congrArg (Expr.smartMul e1201) derivative_73_3)).trans (by with_unfolding_all rfl)

theorem derivative_1203_3 : e1203.diff ⟨3, by decide⟩ = e13563 := (congrArg₂ Expr.smartAdd derivative_1193_3 derivative_1202_3).trans (by with_unfolding_all rfl)

theorem derivative_1204_3 : e1204.diff ⟨3, by decide⟩ = e13566 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1201_3) (congrArg (Expr.smartMul e1201) derivative_62_3)).trans (by with_unfolding_all rfl)

theorem derivative_1205_3 : e1205.diff ⟨3, by decide⟩ = e13567 := (congrArg₂ Expr.smartAdd derivative_1204_3 derivative_1204_3).trans (by with_unfolding_all rfl)

theorem derivative_1206_3 : e1206.diff ⟨3, by decide⟩ = e13570 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1205_3) (congrArg (Expr.smartMul e1205) derivative_227_3)).trans (by with_unfolding_all rfl)

theorem derivative_1207_3 : e1207.diff ⟨3, by decide⟩ = e13573 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e225) derivative_1206_3) (congrArg (Expr.smartMul e1206) derivative_225_3)).trans (by with_unfolding_all rfl)

theorem derivative_1208_3 : e1208.diff ⟨3, by decide⟩ = e13576 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1207_3) (congrArg (Expr.smartMul e1207) derivative_62_3)).trans (by with_unfolding_all rfl)

theorem derivative_1209_3 : e1209.diff ⟨3, by decide⟩ = e13579 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1201_3) (congrArg (Expr.smartMul e1201) derivative_90_3)).trans (by with_unfolding_all rfl)

theorem derivative_1210_3 : e1210.diff ⟨3, by decide⟩ = e13580 := (congrArg₂ Expr.smartAdd derivative_1208_3 derivative_1209_3).trans (by with_unfolding_all rfl)

theorem derivative_1211_3 : e1211.diff ⟨3, by decide⟩ = e13583 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1210_3) (congrArg (Expr.smartMul e1210) derivative_91_3)).trans (by with_unfolding_all rfl)

theorem derivative_1212_3 : e1212.diff ⟨3, by decide⟩ = e13584 := (congrArg₂ Expr.smartAdd derivative_1211_3 derivative_1211_3).trans (by with_unfolding_all rfl)

theorem derivative_1213_3 : e1213.diff ⟨3, by decide⟩ = e13585 := (congrArg Expr.smartNeg derivative_1212_3).trans (by with_unfolding_all rfl)

theorem derivative_1214_3 : e1214.diff ⟨3, by decide⟩ = e13588 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e222) derivative_1213_3) (congrArg (Expr.smartMul e1213) derivative_222_3)).trans (by with_unfolding_all rfl)

theorem derivative_1215_3 : e1215.diff ⟨3, by decide⟩ = e13591 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e220) derivative_1214_3) (congrArg (Expr.smartMul e1214) derivative_220_3)).trans (by with_unfolding_all rfl)

theorem derivative_1216_3 : e1216.diff ⟨3, by decide⟩ = e13594 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1215_3) (congrArg (Expr.smartMul e1215) derivative_126_3)).trans (by with_unfolding_all rfl)

theorem derivative_1217_3 : e1217.diff ⟨3, by decide⟩ = e13595 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1210_3) (congrArg (Expr.smartMul e1210) derivative_67_3)).trans (by with_unfolding_all rfl)

theorem derivative_1218_3 : e1218.diff ⟨3, by decide⟩ = e13598 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1217_3) (congrArg (Expr.smartMul e1217) derivative_127_3)).trans (by with_unfolding_all rfl)

theorem derivative_1219_3 : e1219.diff ⟨3, by decide⟩ = e13599 := (congrArg₂ Expr.smartAdd derivative_1216_3 derivative_1218_3).trans (by with_unfolding_all rfl)

theorem derivative_1220_3 : e1220.diff ⟨3, by decide⟩ = e13600 := (congrArg₂ Expr.smartAdd derivative_1203_3 derivative_1219_3).trans (by with_unfolding_all rfl)

theorem derivative_1221_3 : e1221.diff ⟨3, by decide⟩ = e13603 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1220_3) (congrArg (Expr.smartMul e1220) derivative_125_3)).trans (by with_unfolding_all rfl)

theorem derivative_1222_3 : e1222.diff ⟨3, by decide⟩ = e13604 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1214_3) (congrArg (Expr.smartMul e1214) derivative_101_3)).trans (by with_unfolding_all rfl)

theorem derivative_1223_3 : e1223.diff ⟨3, by decide⟩ = e13605 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1210_3) (congrArg (Expr.smartMul e1210) derivative_86_3)).trans (by with_unfolding_all rfl)

theorem derivative_1224_3 : e1224.diff ⟨3, by decide⟩ = e13606 := (congrArg Expr.smartNeg derivative_1223_3).trans (by with_unfolding_all rfl)

theorem derivative_1225_3 : e1225.diff ⟨3, by decide⟩ = e13607 := (congrArg₂ Expr.smartAdd derivative_1222_3 derivative_1224_3).trans (by with_unfolding_all rfl)

theorem derivative_1226_3 : e1226.diff ⟨3, by decide⟩ = e13610 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1225_3) (congrArg (Expr.smartMul e1225) derivative_111_3)).trans (by with_unfolding_all rfl)

theorem derivative_1227_3 : e1227.diff ⟨3, by decide⟩ = e13611 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1210_3) (congrArg (Expr.smartMul e1210) derivative_101_3)).trans (by with_unfolding_all rfl)

theorem derivative_1228_3 : e1228.diff ⟨3, by decide⟩ = e13612 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1214_3) (congrArg (Expr.smartMul e1214) derivative_86_3)).trans (by with_unfolding_all rfl)

theorem derivative_1229_3 : e1229.diff ⟨3, by decide⟩ = e13613 := (congrArg₂ Expr.smartAdd derivative_1227_3 derivative_1228_3).trans (by with_unfolding_all rfl)

theorem derivative_1230_3 : e1230.diff ⟨3, by decide⟩ = e13616 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1229_3) (congrArg (Expr.smartMul e1229) derivative_104_3)).trans (by with_unfolding_all rfl)

theorem derivative_1231_3 : e1231.diff ⟨3, by decide⟩ = e13617 := (congrArg₂ Expr.smartAdd derivative_1230_3 derivative_1230_3).trans (by with_unfolding_all rfl)

theorem derivative_1232_3 : e1232.diff ⟨3, by decide⟩ = e13618 := (congrArg Expr.smartNeg derivative_1231_3).trans (by with_unfolding_all rfl)

theorem derivative_1233_3 : e1233.diff ⟨3, by decide⟩ = e13621 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e237) derivative_1232_3) (congrArg (Expr.smartMul e1232) derivative_237_3)).trans (by with_unfolding_all rfl)

theorem derivative_1234_3 : e1234.diff ⟨3, by decide⟩ = e13622 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1233_3) (congrArg (Expr.smartMul e1233) derivative_101_3)).trans (by with_unfolding_all rfl)

theorem derivative_1235_3 : e1235.diff ⟨3, by decide⟩ = e13623 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1229_3) (congrArg (Expr.smartMul e1229) derivative_86_3)).trans (by with_unfolding_all rfl)

theorem derivative_1236_3 : e1236.diff ⟨3, by decide⟩ = e13624 := (congrArg₂ Expr.smartAdd derivative_1234_3 derivative_1235_3).trans (by with_unfolding_all rfl)

theorem derivative_1237_3 : e1237.diff ⟨3, by decide⟩ = e13627 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1236_3) (congrArg (Expr.smartMul e1236) derivative_115_3)).trans (by with_unfolding_all rfl)

theorem derivative_1238_3 : e1238.diff ⟨3, by decide⟩ = e13628 := (congrArg₂ Expr.smartAdd derivative_1226_3 derivative_1237_3).trans (by with_unfolding_all rfl)

theorem derivative_1239_3 : e1239.diff ⟨3, by decide⟩ = e13631 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e230) derivative_1238_3) (congrArg (Expr.smartMul e1238) derivative_230_3)).trans (by with_unfolding_all rfl)

theorem derivative_1240_3 : e1240.diff ⟨3, by decide⟩ = e13634 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1239_3) (congrArg (Expr.smartMul e1239) derivative_122_3)).trans (by with_unfolding_all rfl)

theorem derivative_1241_3 : e1241.diff ⟨3, by decide⟩ = e13637 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1233_3) (congrArg (Expr.smartMul e1233) derivative_97_3)).trans (by with_unfolding_all rfl)

theorem derivative_1242_3 : e1242.diff ⟨3, by decide⟩ = e13640 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1214_3) (congrArg (Expr.smartMul e1214) derivative_108_3)).trans (by with_unfolding_all rfl)

theorem derivative_1243_3 : e1243.diff ⟨3, by decide⟩ = e13641 := (congrArg₂ Expr.smartAdd derivative_1241_3 derivative_1242_3).trans (by with_unfolding_all rfl)

theorem derivative_1244_3 : e1244.diff ⟨3, by decide⟩ = e13644 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1243_3) (congrArg (Expr.smartMul e1243) derivative_124_3)).trans (by with_unfolding_all rfl)

theorem derivative_1245_3 : e1245.diff ⟨3, by decide⟩ = e13645 := (congrArg₂ Expr.smartAdd derivative_1240_3 derivative_1244_3).trans (by with_unfolding_all rfl)

theorem derivative_1246_3 : e1246.diff ⟨3, by decide⟩ = e13648 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1245_3) (congrArg (Expr.smartMul e1245) derivative_129_3)).trans (by with_unfolding_all rfl)

theorem derivative_1247_3 : e1247.diff ⟨3, by decide⟩ = e13649 := (congrArg₂ Expr.smartAdd derivative_1221_3 derivative_1246_3).trans (by with_unfolding_all rfl)

theorem derivative_1248_3 : e1248.diff ⟨3, by decide⟩ = e13652 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e240) derivative_1236_3) (congrArg (Expr.smartMul e1236) derivative_240_3)).trans (by with_unfolding_all rfl)

theorem derivative_1249_3 : e1249.diff ⟨3, by decide⟩ = e13655 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1248_3) (congrArg (Expr.smartMul e1248) derivative_119_3)).trans (by with_unfolding_all rfl)

theorem derivative_1250_3 : e1250.diff ⟨3, by decide⟩ = e13656 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1229_3) (congrArg (Expr.smartMul e1229) derivative_101_3)).trans (by with_unfolding_all rfl)

theorem derivative_1251_3 : e1251.diff ⟨3, by decide⟩ = e13657 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1233_3) (congrArg (Expr.smartMul e1233) derivative_86_3)).trans (by with_unfolding_all rfl)

theorem derivative_1252_3 : e1252.diff ⟨3, by decide⟩ = e13658 := (congrArg Expr.smartNeg derivative_1251_3).trans (by with_unfolding_all rfl)

theorem derivative_1253_3 : e1253.diff ⟨3, by decide⟩ = e13659 := (congrArg₂ Expr.smartAdd derivative_1250_3 derivative_1252_3).trans (by with_unfolding_all rfl)

theorem derivative_1254_3 : e1254.diff ⟨3, by decide⟩ = e13662 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1253_3) (congrArg (Expr.smartMul e1253) derivative_120_3)).trans (by with_unfolding_all rfl)

theorem derivative_1255_3 : e1255.diff ⟨3, by decide⟩ = e13663 := (congrArg₂ Expr.smartAdd derivative_1249_3 derivative_1254_3).trans (by with_unfolding_all rfl)

theorem derivative_1256_3 : e1256.diff ⟨3, by decide⟩ = e13664 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1255_3) (congrArg (Expr.smartMul e1255) derivative_73_3)).trans (by with_unfolding_all rfl)

theorem derivative_1257_3 : e1257.diff ⟨3, by decide⟩ = e13665 := (congrArg₂ Expr.smartAdd derivative_1247_3 derivative_1256_3).trans (by with_unfolding_all rfl)

theorem derivative_1258_3 : e1258.diff ⟨3, by decide⟩ = e13668 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1255_3) (congrArg (Expr.smartMul e1255) derivative_121_3)).trans (by with_unfolding_all rfl)

theorem derivative_1259_3 : e1259.diff ⟨3, by decide⟩ = e13669 := (congrArg₂ Expr.smartAdd derivative_1258_3 derivative_1258_3).trans (by with_unfolding_all rfl)

theorem derivative_1260_3 : e1260.diff ⟨3, by decide⟩ = e13672 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e250) derivative_1259_3) (congrArg (Expr.smartMul e1259) derivative_250_3)).trans (by with_unfolding_all rfl)

theorem derivative_1261_3 : e1261.diff ⟨3, by decide⟩ = e13675 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1260_3) (congrArg (Expr.smartMul e1260) derivative_248_3)).trans (by with_unfolding_all rfl)

theorem derivative_1262_3 : e1262.diff ⟨3, by decide⟩ = e13678 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1261_3) (congrArg (Expr.smartMul e1261) derivative_121_3)).trans (by with_unfolding_all rfl)

theorem derivative_1263_3 : e1263.diff ⟨3, by decide⟩ = e13681 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1255_3) (congrArg (Expr.smartMul e1255) derivative_147_3)).trans (by with_unfolding_all rfl)

theorem derivative_1264_3 : e1264.diff ⟨3, by decide⟩ = e13682 := (congrArg₂ Expr.smartAdd derivative_1262_3 derivative_1263_3).trans (by with_unfolding_all rfl)

theorem derivative_1265_3 : e1265.diff ⟨3, by decide⟩ = e13685 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1264_3) (congrArg (Expr.smartMul e1264) derivative_148_3)).trans (by with_unfolding_all rfl)

theorem derivative_1266_3 : e1266.diff ⟨3, by decide⟩ = e13686 := (congrArg₂ Expr.smartAdd derivative_1265_3 derivative_1265_3).trans (by with_unfolding_all rfl)

theorem derivative_1267_3 : e1267.diff ⟨3, by decide⟩ = e13687 := (congrArg Expr.smartNeg derivative_1266_3).trans (by with_unfolding_all rfl)

theorem derivative_1268_3 : e1268.diff ⟨3, by decide⟩ = e13690 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1267_3) (congrArg (Expr.smartMul e1267) derivative_245_3)).trans (by with_unfolding_all rfl)

theorem derivative_1269_3 : e1269.diff ⟨3, by decide⟩ = e13693 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1268_3) (congrArg (Expr.smartMul e1268) derivative_243_3)).trans (by with_unfolding_all rfl)

theorem derivative_1270_3 : e1270.diff ⟨3, by decide⟩ = e13696 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1269_3) (congrArg (Expr.smartMul e1269) derivative_183_3)).trans (by with_unfolding_all rfl)

theorem derivative_1271_3 : e1271.diff ⟨3, by decide⟩ = e13697 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1264_3) (congrArg (Expr.smartMul e1264) derivative_67_3)).trans (by with_unfolding_all rfl)

theorem derivative_1272_3 : e1272.diff ⟨3, by decide⟩ = e13700 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1271_3) (congrArg (Expr.smartMul e1271) derivative_184_3)).trans (by with_unfolding_all rfl)

theorem derivative_1273_3 : e1273.diff ⟨3, by decide⟩ = e13701 := (congrArg₂ Expr.smartAdd derivative_1270_3 derivative_1272_3).trans (by with_unfolding_all rfl)

theorem derivative_1274_3 : e1274.diff ⟨3, by decide⟩ = e13702 := (congrArg₂ Expr.smartAdd derivative_1257_3 derivative_1273_3).trans (by with_unfolding_all rfl)

theorem derivative_1275_3 : e1275.diff ⟨3, by decide⟩ = e13705 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1274_3) (congrArg (Expr.smartMul e1274) derivative_182_3)).trans (by with_unfolding_all rfl)

theorem derivative_1276_3 : e1276.diff ⟨3, by decide⟩ = e13706 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1268_3) (congrArg (Expr.smartMul e1268) derivative_158_3)).trans (by with_unfolding_all rfl)

theorem derivative_1277_3 : e1277.diff ⟨3, by decide⟩ = e13707 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1264_3) (congrArg (Expr.smartMul e1264) derivative_143_3)).trans (by with_unfolding_all rfl)

theorem derivative_1278_3 : e1278.diff ⟨3, by decide⟩ = e13708 := (congrArg Expr.smartNeg derivative_1277_3).trans (by with_unfolding_all rfl)

theorem derivative_1279_3 : e1279.diff ⟨3, by decide⟩ = e13709 := (congrArg₂ Expr.smartAdd derivative_1276_3 derivative_1278_3).trans (by with_unfolding_all rfl)

theorem derivative_1280_3 : e1280.diff ⟨3, by decide⟩ = e13712 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1279_3) (congrArg (Expr.smartMul e1279) derivative_168_3)).trans (by with_unfolding_all rfl)

theorem derivative_1281_3 : e1281.diff ⟨3, by decide⟩ = e13713 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1264_3) (congrArg (Expr.smartMul e1264) derivative_158_3)).trans (by with_unfolding_all rfl)

theorem derivative_1282_3 : e1282.diff ⟨3, by decide⟩ = e13714 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1268_3) (congrArg (Expr.smartMul e1268) derivative_143_3)).trans (by with_unfolding_all rfl)

theorem derivative_1283_3 : e1283.diff ⟨3, by decide⟩ = e13715 := (congrArg₂ Expr.smartAdd derivative_1281_3 derivative_1282_3).trans (by with_unfolding_all rfl)

theorem derivative_1284_3 : e1284.diff ⟨3, by decide⟩ = e13718 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1283_3) (congrArg (Expr.smartMul e1283) derivative_161_3)).trans (by with_unfolding_all rfl)

theorem derivative_1285_3 : e1285.diff ⟨3, by decide⟩ = e13719 := (congrArg₂ Expr.smartAdd derivative_1284_3 derivative_1284_3).trans (by with_unfolding_all rfl)

theorem derivative_1286_3 : e1286.diff ⟨3, by decide⟩ = e13720 := (congrArg Expr.smartNeg derivative_1285_3).trans (by with_unfolding_all rfl)

theorem derivative_1287_3 : e1287.diff ⟨3, by decide⟩ = e13723 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1286_3) (congrArg (Expr.smartMul e1286) derivative_260_3)).trans (by with_unfolding_all rfl)

theorem derivative_1288_3 : e1288.diff ⟨3, by decide⟩ = e13724 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1287_3) (congrArg (Expr.smartMul e1287) derivative_158_3)).trans (by with_unfolding_all rfl)

theorem derivative_1289_3 : e1289.diff ⟨3, by decide⟩ = e13725 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1283_3) (congrArg (Expr.smartMul e1283) derivative_143_3)).trans (by with_unfolding_all rfl)

theorem derivative_1290_3 : e1290.diff ⟨3, by decide⟩ = e13726 := (congrArg₂ Expr.smartAdd derivative_1288_3 derivative_1289_3).trans (by with_unfolding_all rfl)

theorem derivative_1291_3 : e1291.diff ⟨3, by decide⟩ = e13729 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1290_3) (congrArg (Expr.smartMul e1290) derivative_172_3)).trans (by with_unfolding_all rfl)

theorem derivative_1292_3 : e1292.diff ⟨3, by decide⟩ = e13730 := (congrArg₂ Expr.smartAdd derivative_1280_3 derivative_1291_3).trans (by with_unfolding_all rfl)

theorem derivative_1293_3 : e1293.diff ⟨3, by decide⟩ = e13733 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1292_3) (congrArg (Expr.smartMul e1292) derivative_253_3)).trans (by with_unfolding_all rfl)

theorem derivative_1294_3 : e1294.diff ⟨3, by decide⟩ = e13736 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1293_3) (congrArg (Expr.smartMul e1293) derivative_179_3)).trans (by with_unfolding_all rfl)

theorem derivative_1295_3 : e1295.diff ⟨3, by decide⟩ = e13739 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1287_3) (congrArg (Expr.smartMul e1287) derivative_154_3)).trans (by with_unfolding_all rfl)

theorem derivative_1296_3 : e1296.diff ⟨3, by decide⟩ = e13742 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1268_3) (congrArg (Expr.smartMul e1268) derivative_165_3)).trans (by with_unfolding_all rfl)

theorem derivative_1297_3 : e1297.diff ⟨3, by decide⟩ = e13743 := (congrArg₂ Expr.smartAdd derivative_1295_3 derivative_1296_3).trans (by with_unfolding_all rfl)

theorem derivative_1298_3 : e1298.diff ⟨3, by decide⟩ = e13746 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1297_3) (congrArg (Expr.smartMul e1297) derivative_181_3)).trans (by with_unfolding_all rfl)

theorem derivative_1299_3 : e1299.diff ⟨3, by decide⟩ = e13747 := (congrArg₂ Expr.smartAdd derivative_1294_3 derivative_1298_3).trans (by with_unfolding_all rfl)

theorem derivative_1300_3 : e1300.diff ⟨3, by decide⟩ = e13750 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1299_3) (congrArg (Expr.smartMul e1299) derivative_186_3)).trans (by with_unfolding_all rfl)

theorem derivative_1301_3 : e1301.diff ⟨3, by decide⟩ = e13751 := (congrArg₂ Expr.smartAdd derivative_1275_3 derivative_1300_3).trans (by with_unfolding_all rfl)

theorem derivative_1302_3 : e1302.diff ⟨3, by decide⟩ = e13754 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1290_3) (congrArg (Expr.smartMul e1290) derivative_263_3)).trans (by with_unfolding_all rfl)

theorem derivative_1303_3 : e1303.diff ⟨3, by decide⟩ = e13757 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1302_3) (congrArg (Expr.smartMul e1302) derivative_176_3)).trans (by with_unfolding_all rfl)

theorem derivative_1304_3 : e1304.diff ⟨3, by decide⟩ = e13758 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1283_3) (congrArg (Expr.smartMul e1283) derivative_158_3)).trans (by with_unfolding_all rfl)

theorem derivative_1305_3 : e1305.diff ⟨3, by decide⟩ = e13759 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1287_3) (congrArg (Expr.smartMul e1287) derivative_143_3)).trans (by with_unfolding_all rfl)

theorem derivative_1306_3 : e1306.diff ⟨3, by decide⟩ = e13760 := (congrArg Expr.smartNeg derivative_1305_3).trans (by with_unfolding_all rfl)

theorem derivative_1307_3 : e1307.diff ⟨3, by decide⟩ = e13761 := (congrArg₂ Expr.smartAdd derivative_1304_3 derivative_1306_3).trans (by with_unfolding_all rfl)

theorem derivative_1308_3 : e1308.diff ⟨3, by decide⟩ = e13764 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1307_3) (congrArg (Expr.smartMul e1307) derivative_177_3)).trans (by with_unfolding_all rfl)

theorem derivative_1309_3 : e1309.diff ⟨3, by decide⟩ = e13765 := (congrArg₂ Expr.smartAdd derivative_1303_3 derivative_1308_3).trans (by with_unfolding_all rfl)

theorem derivative_1310_3 : e1310.diff ⟨3, by decide⟩ = e13766 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1309_3) (congrArg (Expr.smartMul e1309) derivative_188_3)).trans (by with_unfolding_all rfl)

theorem derivative_1311_3 : e1311.diff ⟨3, by decide⟩ = e13767 := (congrArg₂ Expr.smartAdd derivative_1301_3 derivative_1310_3).trans (by with_unfolding_all rfl)

theorem derivative_194_4 : e194.diff ⟨4, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_4).trans (by with_unfolding_all rfl)

theorem derivative_1143_4 : e1143.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_4) (congrArg (Expr.smartMul e2) derivative_194_4)).trans (by with_unfolding_all rfl)

theorem derivative_191_4 : e191.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_4) (congrArg (Expr.smartMul e6) derivative_6_4)).trans (by with_unfolding_all rfl)

theorem derivative_192_4 : e192.diff ⟨4, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_4).trans (by with_unfolding_all rfl)

theorem derivative_193_4 : e193.diff ⟨4, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_4).trans (by with_unfolding_all rfl)

theorem derivative_1144_4 : e1144.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1143_4) (congrArg (Expr.smartMul e1143) derivative_193_4)).trans (by with_unfolding_all rfl)

theorem derivative_1145_4 : e1145.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1144_4) (congrArg (Expr.smartMul e1144) derivative_5_4)).trans (by with_unfolding_all rfl)

theorem derivative_1146_4 : e1146.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_4) (congrArg (Expr.smartMul e2) derivative_6_4)).trans (by with_unfolding_all rfl)

theorem derivative_1147_4 : e1147.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1146_4) (congrArg (Expr.smartMul e1146) derivative_7_4)).trans (by with_unfolding_all rfl)

theorem derivative_1148_4 : e1148.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1145_4 derivative_1147_4).trans (by with_unfolding_all rfl)

theorem derivative_1149_4 : e1149.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1148_4) (congrArg (Expr.smartMul e1148) derivative_10_4)).trans (by with_unfolding_all rfl)

theorem derivative_1150_4 : e1150.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1148_4) (congrArg (Expr.smartMul e1148) derivative_8_4)).trans (by with_unfolding_all rfl)

theorem derivative_1151_4 : e1151.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1150_4 derivative_1150_4).trans (by with_unfolding_all rfl)

theorem derivative_203_4 : e203.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_4) (congrArg (Expr.smartMul e30) derivative_13_4)).trans (by with_unfolding_all rfl)

theorem derivative_204_4 : e204.diff ⟨4, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_4).trans (by with_unfolding_all rfl)

theorem derivative_1152_4 : e1152.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1151_4) (congrArg (Expr.smartMul e1151) derivative_204_4)).trans (by with_unfolding_all rfl)

theorem derivative_200_4 : e200.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_4) (congrArg (Expr.smartMul e30) derivative_30_4)).trans (by with_unfolding_all rfl)

theorem derivative_201_4 : e201.diff ⟨4, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_4).trans (by with_unfolding_all rfl)

theorem derivative_202_4 : e202.diff ⟨4, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_4).trans (by with_unfolding_all rfl)

theorem derivative_1153_4 : e1153.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1152_4) (congrArg (Expr.smartMul e1152) derivative_202_4)).trans (by with_unfolding_all rfl)

theorem derivative_1154_4 : e1154.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1153_4) (congrArg (Expr.smartMul e1153) derivative_8_4)).trans (by with_unfolding_all rfl)

theorem derivative_1155_4 : e1155.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1148_4) (congrArg (Expr.smartMul e1148) derivative_31_4)).trans (by with_unfolding_all rfl)

theorem derivative_1156_4 : e1156.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_4 derivative_1155_4).trans (by with_unfolding_all rfl)

theorem derivative_1157_4 : e1157.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1156_4) (congrArg (Expr.smartMul e1156) derivative_32_4)).trans (by with_unfolding_all rfl)

theorem derivative_1158_4 : e1158.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1157_4 derivative_1157_4).trans (by with_unfolding_all rfl)

theorem derivative_1159_4 : e1159.diff ⟨4, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1158_4).trans (by with_unfolding_all rfl)

theorem derivative_1160_4 : e1160.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1159_4) (congrArg (Expr.smartMul e1159) derivative_199_4)).trans (by with_unfolding_all rfl)

theorem derivative_1161_4 : e1161.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1160_4) (congrArg (Expr.smartMul e1160) derivative_197_4)).trans (by with_unfolding_all rfl)

theorem derivative_1162_4 : e1162.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1161_4) (congrArg (Expr.smartMul e1161) derivative_68_4)).trans (by with_unfolding_all rfl)

theorem derivative_1163_4 : e1163.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1156_4) (congrArg (Expr.smartMul e1156) derivative_67_4)).trans (by with_unfolding_all rfl)

theorem derivative_1164_4 : e1164.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1163_4) (congrArg (Expr.smartMul e1163) derivative_69_4)).trans (by with_unfolding_all rfl)

theorem derivative_1165_4 : e1165.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1162_4 derivative_1164_4).trans (by with_unfolding_all rfl)

theorem derivative_1166_4 : e1166.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1149_4 derivative_1165_4).trans (by with_unfolding_all rfl)

theorem derivative_1167_4 : e1167.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1166_4) (congrArg (Expr.smartMul e1166) derivative_66_4)).trans (by with_unfolding_all rfl)

theorem derivative_1168_4 : e1168.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1160_4) (congrArg (Expr.smartMul e1160) derivative_42_4)).trans (by with_unfolding_all rfl)

theorem derivative_1169_4 : e1169.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1156_4) (congrArg (Expr.smartMul e1156) derivative_26_4)).trans (by with_unfolding_all rfl)

theorem derivative_1170_4 : e1170.diff ⟨4, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1169_4).trans (by with_unfolding_all rfl)

theorem derivative_1171_4 : e1171.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1168_4 derivative_1170_4).trans (by with_unfolding_all rfl)

theorem derivative_1172_4 : e1172.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1171_4) (congrArg (Expr.smartMul e1171) derivative_52_4)).trans (by with_unfolding_all rfl)

theorem derivative_1173_4 : e1173.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1156_4) (congrArg (Expr.smartMul e1156) derivative_42_4)).trans (by with_unfolding_all rfl)

theorem derivative_1174_4 : e1174.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1160_4) (congrArg (Expr.smartMul e1160) derivative_26_4)).trans (by with_unfolding_all rfl)

theorem derivative_1175_4 : e1175.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_4 derivative_1174_4).trans (by with_unfolding_all rfl)

theorem derivative_1176_4 : e1176.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1175_4) (congrArg (Expr.smartMul e1175) derivative_45_4)).trans (by with_unfolding_all rfl)

theorem derivative_1177_4 : e1177.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1176_4 derivative_1176_4).trans (by with_unfolding_all rfl)

theorem derivative_1178_4 : e1178.diff ⟨4, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1177_4).trans (by with_unfolding_all rfl)

theorem derivative_1179_4 : e1179.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e214) derivative_1178_4) (congrArg (Expr.smartMul e1178) derivative_214_4)).trans (by with_unfolding_all rfl)

theorem derivative_1180_4 : e1180.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1179_4) (congrArg (Expr.smartMul e1179) derivative_42_4)).trans (by with_unfolding_all rfl)

theorem derivative_1181_4 : e1181.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1175_4) (congrArg (Expr.smartMul e1175) derivative_26_4)).trans (by with_unfolding_all rfl)

theorem derivative_1182_4 : e1182.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1180_4 derivative_1181_4).trans (by with_unfolding_all rfl)

theorem derivative_1183_4 : e1183.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1182_4) (congrArg (Expr.smartMul e1182) derivative_56_4)).trans (by with_unfolding_all rfl)

theorem derivative_1184_4 : e1184.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1172_4 derivative_1183_4).trans (by with_unfolding_all rfl)

theorem derivative_1185_4 : e1185.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1184_4) (congrArg (Expr.smartMul e1184) derivative_207_4)).trans (by with_unfolding_all rfl)

theorem derivative_1186_4 : e1186.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1185_4) (congrArg (Expr.smartMul e1185) derivative_63_4)).trans (by with_unfolding_all rfl)

theorem derivative_1187_4 : e1187.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1179_4) (congrArg (Expr.smartMul e1179) derivative_38_4)).trans (by with_unfolding_all rfl)

theorem derivative_1188_4 : e1188.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1160_4) (congrArg (Expr.smartMul e1160) derivative_49_4)).trans (by with_unfolding_all rfl)

theorem derivative_1189_4 : e1189.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1187_4 derivative_1188_4).trans (by with_unfolding_all rfl)

theorem derivative_1190_4 : e1190.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1189_4) (congrArg (Expr.smartMul e1189) derivative_65_4)).trans (by with_unfolding_all rfl)

theorem derivative_1191_4 : e1191.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1186_4 derivative_1190_4).trans (by with_unfolding_all rfl)

theorem derivative_1192_4 : e1192.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1191_4) (congrArg (Expr.smartMul e1191) derivative_71_4)).trans (by with_unfolding_all rfl)

theorem derivative_1193_4 : e1193.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1167_4 derivative_1192_4).trans (by with_unfolding_all rfl)

theorem derivative_1194_4 : e1194.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e217) derivative_1182_4) (congrArg (Expr.smartMul e1182) derivative_217_4)).trans (by with_unfolding_all rfl)

theorem derivative_1195_4 : e1195.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1194_4) (congrArg (Expr.smartMul e1194) derivative_60_4)).trans (by with_unfolding_all rfl)

theorem derivative_1196_4 : e1196.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1175_4) (congrArg (Expr.smartMul e1175) derivative_42_4)).trans (by with_unfolding_all rfl)

theorem derivative_1197_4 : e1197.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1179_4) (congrArg (Expr.smartMul e1179) derivative_26_4)).trans (by with_unfolding_all rfl)

theorem derivative_1198_4 : e1198.diff ⟨4, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1197_4).trans (by with_unfolding_all rfl)

theorem derivative_1199_4 : e1199.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1196_4 derivative_1198_4).trans (by with_unfolding_all rfl)

theorem derivative_1200_4 : e1200.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1199_4) (congrArg (Expr.smartMul e1199) derivative_61_4)).trans (by with_unfolding_all rfl)

theorem derivative_1201_4 : e1201.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1195_4 derivative_1200_4).trans (by with_unfolding_all rfl)

theorem derivative_1202_4 : e1202.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1201_4) (congrArg (Expr.smartMul e1201) derivative_73_4)).trans (by with_unfolding_all rfl)

theorem derivative_1203_4 : e1203.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_4 derivative_1202_4).trans (by with_unfolding_all rfl)

theorem derivative_1204_4 : e1204.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1201_4) (congrArg (Expr.smartMul e1201) derivative_62_4)).trans (by with_unfolding_all rfl)

theorem derivative_1205_4 : e1205.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1204_4 derivative_1204_4).trans (by with_unfolding_all rfl)

theorem derivative_1206_4 : e1206.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1205_4) (congrArg (Expr.smartMul e1205) derivative_227_4)).trans (by with_unfolding_all rfl)

theorem derivative_1207_4 : e1207.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e225) derivative_1206_4) (congrArg (Expr.smartMul e1206) derivative_225_4)).trans (by with_unfolding_all rfl)

theorem derivative_1208_4 : e1208.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1207_4) (congrArg (Expr.smartMul e1207) derivative_62_4)).trans (by with_unfolding_all rfl)

theorem derivative_1209_4 : e1209.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1201_4) (congrArg (Expr.smartMul e1201) derivative_90_4)).trans (by with_unfolding_all rfl)

theorem derivative_1210_4 : e1210.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_4 derivative_1209_4).trans (by with_unfolding_all rfl)

theorem derivative_1211_4 : e1211.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1210_4) (congrArg (Expr.smartMul e1210) derivative_91_4)).trans (by with_unfolding_all rfl)

theorem derivative_1212_4 : e1212.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1211_4 derivative_1211_4).trans (by with_unfolding_all rfl)

theorem derivative_1213_4 : e1213.diff ⟨4, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1212_4).trans (by with_unfolding_all rfl)

theorem derivative_1214_4 : e1214.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e222) derivative_1213_4) (congrArg (Expr.smartMul e1213) derivative_222_4)).trans (by with_unfolding_all rfl)

theorem derivative_1215_4 : e1215.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e220) derivative_1214_4) (congrArg (Expr.smartMul e1214) derivative_220_4)).trans (by with_unfolding_all rfl)

theorem derivative_1216_4 : e1216.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1215_4) (congrArg (Expr.smartMul e1215) derivative_126_4)).trans (by with_unfolding_all rfl)

theorem derivative_1217_4 : e1217.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1210_4) (congrArg (Expr.smartMul e1210) derivative_67_4)).trans (by with_unfolding_all rfl)

theorem derivative_1218_4 : e1218.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1217_4) (congrArg (Expr.smartMul e1217) derivative_127_4)).trans (by with_unfolding_all rfl)

theorem derivative_1219_4 : e1219.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1216_4 derivative_1218_4).trans (by with_unfolding_all rfl)

theorem derivative_1220_4 : e1220.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1203_4 derivative_1219_4).trans (by with_unfolding_all rfl)

theorem derivative_1221_4 : e1221.diff ⟨4, by decide⟩ = e13768 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1220_4) (congrArg (Expr.smartMul e1220) derivative_125_4)).trans (by with_unfolding_all rfl)

theorem derivative_1222_4 : e1222.diff ⟨4, by decide⟩ = e13769 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1214_4) (congrArg (Expr.smartMul e1214) derivative_101_4)).trans (by with_unfolding_all rfl)

theorem derivative_1223_4 : e1223.diff ⟨4, by decide⟩ = e13770 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1210_4) (congrArg (Expr.smartMul e1210) derivative_86_4)).trans (by with_unfolding_all rfl)

theorem derivative_1224_4 : e1224.diff ⟨4, by decide⟩ = e13771 := (congrArg Expr.smartNeg derivative_1223_4).trans (by with_unfolding_all rfl)

theorem derivative_1225_4 : e1225.diff ⟨4, by decide⟩ = e13772 := (congrArg₂ Expr.smartAdd derivative_1222_4 derivative_1224_4).trans (by with_unfolding_all rfl)

theorem derivative_1226_4 : e1226.diff ⟨4, by decide⟩ = e13775 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1225_4) (congrArg (Expr.smartMul e1225) derivative_111_4)).trans (by with_unfolding_all rfl)

theorem derivative_1227_4 : e1227.diff ⟨4, by decide⟩ = e13776 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1210_4) (congrArg (Expr.smartMul e1210) derivative_101_4)).trans (by with_unfolding_all rfl)

theorem derivative_1228_4 : e1228.diff ⟨4, by decide⟩ = e13777 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1214_4) (congrArg (Expr.smartMul e1214) derivative_86_4)).trans (by with_unfolding_all rfl)

theorem derivative_1229_4 : e1229.diff ⟨4, by decide⟩ = e13778 := (congrArg₂ Expr.smartAdd derivative_1227_4 derivative_1228_4).trans (by with_unfolding_all rfl)

theorem derivative_1230_4 : e1230.diff ⟨4, by decide⟩ = e13781 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1229_4) (congrArg (Expr.smartMul e1229) derivative_104_4)).trans (by with_unfolding_all rfl)

theorem derivative_1231_4 : e1231.diff ⟨4, by decide⟩ = e13782 := (congrArg₂ Expr.smartAdd derivative_1230_4 derivative_1230_4).trans (by with_unfolding_all rfl)

theorem derivative_1232_4 : e1232.diff ⟨4, by decide⟩ = e13783 := (congrArg Expr.smartNeg derivative_1231_4).trans (by with_unfolding_all rfl)

theorem derivative_1233_4 : e1233.diff ⟨4, by decide⟩ = e13786 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e237) derivative_1232_4) (congrArg (Expr.smartMul e1232) derivative_237_4)).trans (by with_unfolding_all rfl)

theorem derivative_1234_4 : e1234.diff ⟨4, by decide⟩ = e13789 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1233_4) (congrArg (Expr.smartMul e1233) derivative_101_4)).trans (by with_unfolding_all rfl)

theorem derivative_1235_4 : e1235.diff ⟨4, by decide⟩ = e13792 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1229_4) (congrArg (Expr.smartMul e1229) derivative_86_4)).trans (by with_unfolding_all rfl)

theorem derivative_1236_4 : e1236.diff ⟨4, by decide⟩ = e13793 := (congrArg₂ Expr.smartAdd derivative_1234_4 derivative_1235_4).trans (by with_unfolding_all rfl)

theorem derivative_1237_4 : e1237.diff ⟨4, by decide⟩ = e13796 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1236_4) (congrArg (Expr.smartMul e1236) derivative_115_4)).trans (by with_unfolding_all rfl)

theorem derivative_1238_4 : e1238.diff ⟨4, by decide⟩ = e13797 := (congrArg₂ Expr.smartAdd derivative_1226_4 derivative_1237_4).trans (by with_unfolding_all rfl)

theorem derivative_1239_4 : e1239.diff ⟨4, by decide⟩ = e13800 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e230) derivative_1238_4) (congrArg (Expr.smartMul e1238) derivative_230_4)).trans (by with_unfolding_all rfl)

theorem derivative_1240_4 : e1240.diff ⟨4, by decide⟩ = e13803 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1239_4) (congrArg (Expr.smartMul e1239) derivative_122_4)).trans (by with_unfolding_all rfl)

theorem derivative_1241_4 : e1241.diff ⟨4, by decide⟩ = e13804 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1233_4) (congrArg (Expr.smartMul e1233) derivative_97_4)).trans (by with_unfolding_all rfl)

theorem derivative_1242_4 : e1242.diff ⟨4, by decide⟩ = e13805 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1214_4) (congrArg (Expr.smartMul e1214) derivative_108_4)).trans (by with_unfolding_all rfl)

theorem derivative_1243_4 : e1243.diff ⟨4, by decide⟩ = e13806 := (congrArg₂ Expr.smartAdd derivative_1241_4 derivative_1242_4).trans (by with_unfolding_all rfl)

theorem derivative_1244_4 : e1244.diff ⟨4, by decide⟩ = e13809 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1243_4) (congrArg (Expr.smartMul e1243) derivative_124_4)).trans (by with_unfolding_all rfl)

theorem derivative_1245_4 : e1245.diff ⟨4, by decide⟩ = e13810 := (congrArg₂ Expr.smartAdd derivative_1240_4 derivative_1244_4).trans (by with_unfolding_all rfl)

theorem derivative_1246_4 : e1246.diff ⟨4, by decide⟩ = e13811 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1245_4) (congrArg (Expr.smartMul e1245) derivative_129_4)).trans (by with_unfolding_all rfl)

theorem derivative_1247_4 : e1247.diff ⟨4, by decide⟩ = e13812 := (congrArg₂ Expr.smartAdd derivative_1221_4 derivative_1246_4).trans (by with_unfolding_all rfl)

theorem derivative_1248_4 : e1248.diff ⟨4, by decide⟩ = e13815 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e240) derivative_1236_4) (congrArg (Expr.smartMul e1236) derivative_240_4)).trans (by with_unfolding_all rfl)

theorem derivative_1249_4 : e1249.diff ⟨4, by decide⟩ = e13818 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1248_4) (congrArg (Expr.smartMul e1248) derivative_119_4)).trans (by with_unfolding_all rfl)

theorem derivative_1250_4 : e1250.diff ⟨4, by decide⟩ = e13821 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1229_4) (congrArg (Expr.smartMul e1229) derivative_101_4)).trans (by with_unfolding_all rfl)

theorem derivative_1251_4 : e1251.diff ⟨4, by decide⟩ = e13824 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1233_4) (congrArg (Expr.smartMul e1233) derivative_86_4)).trans (by with_unfolding_all rfl)

theorem derivative_1252_4 : e1252.diff ⟨4, by decide⟩ = e13825 := (congrArg Expr.smartNeg derivative_1251_4).trans (by with_unfolding_all rfl)

theorem derivative_1253_4 : e1253.diff ⟨4, by decide⟩ = e13826 := (congrArg₂ Expr.smartAdd derivative_1250_4 derivative_1252_4).trans (by with_unfolding_all rfl)

theorem derivative_1254_4 : e1254.diff ⟨4, by decide⟩ = e13829 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1253_4) (congrArg (Expr.smartMul e1253) derivative_120_4)).trans (by with_unfolding_all rfl)

theorem derivative_1255_4 : e1255.diff ⟨4, by decide⟩ = e13830 := (congrArg₂ Expr.smartAdd derivative_1249_4 derivative_1254_4).trans (by with_unfolding_all rfl)

theorem derivative_1256_4 : e1256.diff ⟨4, by decide⟩ = e13831 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1255_4) (congrArg (Expr.smartMul e1255) derivative_73_4)).trans (by with_unfolding_all rfl)

theorem derivative_1257_4 : e1257.diff ⟨4, by decide⟩ = e13832 := (congrArg₂ Expr.smartAdd derivative_1247_4 derivative_1256_4).trans (by with_unfolding_all rfl)

theorem derivative_1258_4 : e1258.diff ⟨4, by decide⟩ = e13835 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1255_4) (congrArg (Expr.smartMul e1255) derivative_121_4)).trans (by with_unfolding_all rfl)

theorem derivative_1259_4 : e1259.diff ⟨4, by decide⟩ = e13836 := (congrArg₂ Expr.smartAdd derivative_1258_4 derivative_1258_4).trans (by with_unfolding_all rfl)

theorem derivative_1260_4 : e1260.diff ⟨4, by decide⟩ = e13839 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e250) derivative_1259_4) (congrArg (Expr.smartMul e1259) derivative_250_4)).trans (by with_unfolding_all rfl)

theorem derivative_1261_4 : e1261.diff ⟨4, by decide⟩ = e13842 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1260_4) (congrArg (Expr.smartMul e1260) derivative_248_4)).trans (by with_unfolding_all rfl)

theorem derivative_1262_4 : e1262.diff ⟨4, by decide⟩ = e13845 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1261_4) (congrArg (Expr.smartMul e1261) derivative_121_4)).trans (by with_unfolding_all rfl)

theorem derivative_1263_4 : e1263.diff ⟨4, by decide⟩ = e13848 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1255_4) (congrArg (Expr.smartMul e1255) derivative_147_4)).trans (by with_unfolding_all rfl)

theorem derivative_1264_4 : e1264.diff ⟨4, by decide⟩ = e13849 := (congrArg₂ Expr.smartAdd derivative_1262_4 derivative_1263_4).trans (by with_unfolding_all rfl)

theorem derivative_1265_4 : e1265.diff ⟨4, by decide⟩ = e13852 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1264_4) (congrArg (Expr.smartMul e1264) derivative_148_4)).trans (by with_unfolding_all rfl)

theorem derivative_1266_4 : e1266.diff ⟨4, by decide⟩ = e13853 := (congrArg₂ Expr.smartAdd derivative_1265_4 derivative_1265_4).trans (by with_unfolding_all rfl)

theorem derivative_1267_4 : e1267.diff ⟨4, by decide⟩ = e13854 := (congrArg Expr.smartNeg derivative_1266_4).trans (by with_unfolding_all rfl)

theorem derivative_1268_4 : e1268.diff ⟨4, by decide⟩ = e13857 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1267_4) (congrArg (Expr.smartMul e1267) derivative_245_4)).trans (by with_unfolding_all rfl)

theorem derivative_1269_4 : e1269.diff ⟨4, by decide⟩ = e13860 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1268_4) (congrArg (Expr.smartMul e1268) derivative_243_4)).trans (by with_unfolding_all rfl)

theorem derivative_1270_4 : e1270.diff ⟨4, by decide⟩ = e13863 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1269_4) (congrArg (Expr.smartMul e1269) derivative_183_4)).trans (by with_unfolding_all rfl)

theorem derivative_1271_4 : e1271.diff ⟨4, by decide⟩ = e13864 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1264_4) (congrArg (Expr.smartMul e1264) derivative_67_4)).trans (by with_unfolding_all rfl)

theorem derivative_1272_4 : e1272.diff ⟨4, by decide⟩ = e13867 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1271_4) (congrArg (Expr.smartMul e1271) derivative_184_4)).trans (by with_unfolding_all rfl)

theorem derivative_1273_4 : e1273.diff ⟨4, by decide⟩ = e13868 := (congrArg₂ Expr.smartAdd derivative_1270_4 derivative_1272_4).trans (by with_unfolding_all rfl)

theorem derivative_1274_4 : e1274.diff ⟨4, by decide⟩ = e13869 := (congrArg₂ Expr.smartAdd derivative_1257_4 derivative_1273_4).trans (by with_unfolding_all rfl)

theorem derivative_1275_4 : e1275.diff ⟨4, by decide⟩ = e13872 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1274_4) (congrArg (Expr.smartMul e1274) derivative_182_4)).trans (by with_unfolding_all rfl)

theorem derivative_1276_4 : e1276.diff ⟨4, by decide⟩ = e13873 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1268_4) (congrArg (Expr.smartMul e1268) derivative_158_4)).trans (by with_unfolding_all rfl)

theorem derivative_1277_4 : e1277.diff ⟨4, by decide⟩ = e13874 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1264_4) (congrArg (Expr.smartMul e1264) derivative_143_4)).trans (by with_unfolding_all rfl)

theorem derivative_1278_4 : e1278.diff ⟨4, by decide⟩ = e13875 := (congrArg Expr.smartNeg derivative_1277_4).trans (by with_unfolding_all rfl)

theorem derivative_1279_4 : e1279.diff ⟨4, by decide⟩ = e13876 := (congrArg₂ Expr.smartAdd derivative_1276_4 derivative_1278_4).trans (by with_unfolding_all rfl)

theorem derivative_1280_4 : e1280.diff ⟨4, by decide⟩ = e13879 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1279_4) (congrArg (Expr.smartMul e1279) derivative_168_4)).trans (by with_unfolding_all rfl)

theorem derivative_1281_4 : e1281.diff ⟨4, by decide⟩ = e13880 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1264_4) (congrArg (Expr.smartMul e1264) derivative_158_4)).trans (by with_unfolding_all rfl)

theorem derivative_1282_4 : e1282.diff ⟨4, by decide⟩ = e13881 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1268_4) (congrArg (Expr.smartMul e1268) derivative_143_4)).trans (by with_unfolding_all rfl)

theorem derivative_1283_4 : e1283.diff ⟨4, by decide⟩ = e13882 := (congrArg₂ Expr.smartAdd derivative_1281_4 derivative_1282_4).trans (by with_unfolding_all rfl)

theorem derivative_1284_4 : e1284.diff ⟨4, by decide⟩ = e13885 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1283_4) (congrArg (Expr.smartMul e1283) derivative_161_4)).trans (by with_unfolding_all rfl)

theorem derivative_1285_4 : e1285.diff ⟨4, by decide⟩ = e13886 := (congrArg₂ Expr.smartAdd derivative_1284_4 derivative_1284_4).trans (by with_unfolding_all rfl)

theorem derivative_1286_4 : e1286.diff ⟨4, by decide⟩ = e13887 := (congrArg Expr.smartNeg derivative_1285_4).trans (by with_unfolding_all rfl)

theorem derivative_1287_4 : e1287.diff ⟨4, by decide⟩ = e13890 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1286_4) (congrArg (Expr.smartMul e1286) derivative_260_4)).trans (by with_unfolding_all rfl)

theorem derivative_1288_4 : e1288.diff ⟨4, by decide⟩ = e13891 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1287_4) (congrArg (Expr.smartMul e1287) derivative_158_4)).trans (by with_unfolding_all rfl)

theorem derivative_1289_4 : e1289.diff ⟨4, by decide⟩ = e13892 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1283_4) (congrArg (Expr.smartMul e1283) derivative_143_4)).trans (by with_unfolding_all rfl)

theorem derivative_1290_4 : e1290.diff ⟨4, by decide⟩ = e13893 := (congrArg₂ Expr.smartAdd derivative_1288_4 derivative_1289_4).trans (by with_unfolding_all rfl)

theorem derivative_1291_4 : e1291.diff ⟨4, by decide⟩ = e13896 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1290_4) (congrArg (Expr.smartMul e1290) derivative_172_4)).trans (by with_unfolding_all rfl)

theorem derivative_1292_4 : e1292.diff ⟨4, by decide⟩ = e13897 := (congrArg₂ Expr.smartAdd derivative_1280_4 derivative_1291_4).trans (by with_unfolding_all rfl)

theorem derivative_1293_4 : e1293.diff ⟨4, by decide⟩ = e13900 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1292_4) (congrArg (Expr.smartMul e1292) derivative_253_4)).trans (by with_unfolding_all rfl)

theorem derivative_1294_4 : e1294.diff ⟨4, by decide⟩ = e13903 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1293_4) (congrArg (Expr.smartMul e1293) derivative_179_4)).trans (by with_unfolding_all rfl)

theorem derivative_1295_4 : e1295.diff ⟨4, by decide⟩ = e13906 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1287_4) (congrArg (Expr.smartMul e1287) derivative_154_4)).trans (by with_unfolding_all rfl)

theorem derivative_1296_4 : e1296.diff ⟨4, by decide⟩ = e13909 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1268_4) (congrArg (Expr.smartMul e1268) derivative_165_4)).trans (by with_unfolding_all rfl)

theorem derivative_1297_4 : e1297.diff ⟨4, by decide⟩ = e13910 := (congrArg₂ Expr.smartAdd derivative_1295_4 derivative_1296_4).trans (by with_unfolding_all rfl)

theorem derivative_1298_4 : e1298.diff ⟨4, by decide⟩ = e13913 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1297_4) (congrArg (Expr.smartMul e1297) derivative_181_4)).trans (by with_unfolding_all rfl)

theorem derivative_1299_4 : e1299.diff ⟨4, by decide⟩ = e13914 := (congrArg₂ Expr.smartAdd derivative_1294_4 derivative_1298_4).trans (by with_unfolding_all rfl)

theorem derivative_1300_4 : e1300.diff ⟨4, by decide⟩ = e13917 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1299_4) (congrArg (Expr.smartMul e1299) derivative_186_4)).trans (by with_unfolding_all rfl)

theorem derivative_1301_4 : e1301.diff ⟨4, by decide⟩ = e13918 := (congrArg₂ Expr.smartAdd derivative_1275_4 derivative_1300_4).trans (by with_unfolding_all rfl)

theorem derivative_1302_4 : e1302.diff ⟨4, by decide⟩ = e13921 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1290_4) (congrArg (Expr.smartMul e1290) derivative_263_4)).trans (by with_unfolding_all rfl)

theorem derivative_1303_4 : e1303.diff ⟨4, by decide⟩ = e13924 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1302_4) (congrArg (Expr.smartMul e1302) derivative_176_4)).trans (by with_unfolding_all rfl)

theorem derivative_1304_4 : e1304.diff ⟨4, by decide⟩ = e13925 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1283_4) (congrArg (Expr.smartMul e1283) derivative_158_4)).trans (by with_unfolding_all rfl)

theorem derivative_1305_4 : e1305.diff ⟨4, by decide⟩ = e13926 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1287_4) (congrArg (Expr.smartMul e1287) derivative_143_4)).trans (by with_unfolding_all rfl)

theorem derivative_1306_4 : e1306.diff ⟨4, by decide⟩ = e13927 := (congrArg Expr.smartNeg derivative_1305_4).trans (by with_unfolding_all rfl)

theorem derivative_1307_4 : e1307.diff ⟨4, by decide⟩ = e13928 := (congrArg₂ Expr.smartAdd derivative_1304_4 derivative_1306_4).trans (by with_unfolding_all rfl)

theorem derivative_1308_4 : e1308.diff ⟨4, by decide⟩ = e13931 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1307_4) (congrArg (Expr.smartMul e1307) derivative_177_4)).trans (by with_unfolding_all rfl)

theorem derivative_1309_4 : e1309.diff ⟨4, by decide⟩ = e13932 := (congrArg₂ Expr.smartAdd derivative_1303_4 derivative_1308_4).trans (by with_unfolding_all rfl)

theorem derivative_1310_4 : e1310.diff ⟨4, by decide⟩ = e13933 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1309_4) (congrArg (Expr.smartMul e1309) derivative_188_4)).trans (by with_unfolding_all rfl)

theorem derivative_1311_4 : e1311.diff ⟨4, by decide⟩ = e13934 := (congrArg₂ Expr.smartAdd derivative_1301_4 derivative_1310_4).trans (by with_unfolding_all rfl)

theorem derivative_194_5 : e194.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_5).trans (by with_unfolding_all rfl)

theorem derivative_1143_5 : e1143.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_5) (congrArg (Expr.smartMul e2) derivative_194_5)).trans (by with_unfolding_all rfl)

theorem derivative_191_5 : e191.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_5) (congrArg (Expr.smartMul e6) derivative_6_5)).trans (by with_unfolding_all rfl)

theorem derivative_192_5 : e192.diff ⟨5, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_5).trans (by with_unfolding_all rfl)

theorem derivative_193_5 : e193.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_5).trans (by with_unfolding_all rfl)

theorem derivative_1144_5 : e1144.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1143_5) (congrArg (Expr.smartMul e1143) derivative_193_5)).trans (by with_unfolding_all rfl)

theorem derivative_1145_5 : e1145.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1144_5) (congrArg (Expr.smartMul e1144) derivative_5_5)).trans (by with_unfolding_all rfl)

theorem derivative_1146_5 : e1146.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_5) (congrArg (Expr.smartMul e2) derivative_6_5)).trans (by with_unfolding_all rfl)

theorem derivative_1147_5 : e1147.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1146_5) (congrArg (Expr.smartMul e1146) derivative_7_5)).trans (by with_unfolding_all rfl)

theorem derivative_1148_5 : e1148.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1145_5 derivative_1147_5).trans (by with_unfolding_all rfl)

theorem derivative_1149_5 : e1149.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1148_5) (congrArg (Expr.smartMul e1148) derivative_10_5)).trans (by with_unfolding_all rfl)

theorem derivative_1150_5 : e1150.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1148_5) (congrArg (Expr.smartMul e1148) derivative_8_5)).trans (by with_unfolding_all rfl)

theorem derivative_1151_5 : e1151.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1150_5 derivative_1150_5).trans (by with_unfolding_all rfl)

theorem derivative_203_5 : e203.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_5) (congrArg (Expr.smartMul e30) derivative_13_5)).trans (by with_unfolding_all rfl)

theorem derivative_204_5 : e204.diff ⟨5, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_5).trans (by with_unfolding_all rfl)

theorem derivative_1152_5 : e1152.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1151_5) (congrArg (Expr.smartMul e1151) derivative_204_5)).trans (by with_unfolding_all rfl)

theorem derivative_200_5 : e200.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_5) (congrArg (Expr.smartMul e30) derivative_30_5)).trans (by with_unfolding_all rfl)

theorem derivative_201_5 : e201.diff ⟨5, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_5).trans (by with_unfolding_all rfl)

theorem derivative_202_5 : e202.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_5).trans (by with_unfolding_all rfl)

theorem derivative_1153_5 : e1153.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1152_5) (congrArg (Expr.smartMul e1152) derivative_202_5)).trans (by with_unfolding_all rfl)

theorem derivative_1154_5 : e1154.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1153_5) (congrArg (Expr.smartMul e1153) derivative_8_5)).trans (by with_unfolding_all rfl)

theorem derivative_1155_5 : e1155.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1148_5) (congrArg (Expr.smartMul e1148) derivative_31_5)).trans (by with_unfolding_all rfl)

theorem derivative_1156_5 : e1156.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_5 derivative_1155_5).trans (by with_unfolding_all rfl)

theorem derivative_1157_5 : e1157.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1156_5) (congrArg (Expr.smartMul e1156) derivative_32_5)).trans (by with_unfolding_all rfl)

theorem derivative_1158_5 : e1158.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1157_5 derivative_1157_5).trans (by with_unfolding_all rfl)

theorem derivative_1159_5 : e1159.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1158_5).trans (by with_unfolding_all rfl)

theorem derivative_1160_5 : e1160.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1159_5) (congrArg (Expr.smartMul e1159) derivative_199_5)).trans (by with_unfolding_all rfl)

theorem derivative_1161_5 : e1161.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1160_5) (congrArg (Expr.smartMul e1160) derivative_197_5)).trans (by with_unfolding_all rfl)

theorem derivative_1162_5 : e1162.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1161_5) (congrArg (Expr.smartMul e1161) derivative_68_5)).trans (by with_unfolding_all rfl)

theorem derivative_1163_5 : e1163.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1156_5) (congrArg (Expr.smartMul e1156) derivative_67_5)).trans (by with_unfolding_all rfl)

theorem derivative_1164_5 : e1164.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1163_5) (congrArg (Expr.smartMul e1163) derivative_69_5)).trans (by with_unfolding_all rfl)

theorem derivative_1165_5 : e1165.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1162_5 derivative_1164_5).trans (by with_unfolding_all rfl)

theorem derivative_1166_5 : e1166.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1149_5 derivative_1165_5).trans (by with_unfolding_all rfl)

theorem derivative_1167_5 : e1167.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1166_5) (congrArg (Expr.smartMul e1166) derivative_66_5)).trans (by with_unfolding_all rfl)

theorem derivative_1168_5 : e1168.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1160_5) (congrArg (Expr.smartMul e1160) derivative_42_5)).trans (by with_unfolding_all rfl)

theorem derivative_1169_5 : e1169.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1156_5) (congrArg (Expr.smartMul e1156) derivative_26_5)).trans (by with_unfolding_all rfl)

theorem derivative_1170_5 : e1170.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1169_5).trans (by with_unfolding_all rfl)

theorem derivative_1171_5 : e1171.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1168_5 derivative_1170_5).trans (by with_unfolding_all rfl)

theorem derivative_1172_5 : e1172.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1171_5) (congrArg (Expr.smartMul e1171) derivative_52_5)).trans (by with_unfolding_all rfl)

theorem derivative_1173_5 : e1173.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1156_5) (congrArg (Expr.smartMul e1156) derivative_42_5)).trans (by with_unfolding_all rfl)

theorem derivative_1174_5 : e1174.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1160_5) (congrArg (Expr.smartMul e1160) derivative_26_5)).trans (by with_unfolding_all rfl)

theorem derivative_1175_5 : e1175.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_5 derivative_1174_5).trans (by with_unfolding_all rfl)

theorem derivative_1176_5 : e1176.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1175_5) (congrArg (Expr.smartMul e1175) derivative_45_5)).trans (by with_unfolding_all rfl)

theorem derivative_1177_5 : e1177.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1176_5 derivative_1176_5).trans (by with_unfolding_all rfl)

theorem derivative_1178_5 : e1178.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1177_5).trans (by with_unfolding_all rfl)

theorem derivative_1179_5 : e1179.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e214) derivative_1178_5) (congrArg (Expr.smartMul e1178) derivative_214_5)).trans (by with_unfolding_all rfl)

theorem derivative_1180_5 : e1180.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1179_5) (congrArg (Expr.smartMul e1179) derivative_42_5)).trans (by with_unfolding_all rfl)

theorem derivative_1181_5 : e1181.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1175_5) (congrArg (Expr.smartMul e1175) derivative_26_5)).trans (by with_unfolding_all rfl)

theorem derivative_1182_5 : e1182.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1180_5 derivative_1181_5).trans (by with_unfolding_all rfl)

theorem derivative_1183_5 : e1183.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1182_5) (congrArg (Expr.smartMul e1182) derivative_56_5)).trans (by with_unfolding_all rfl)

theorem derivative_1184_5 : e1184.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1172_5 derivative_1183_5).trans (by with_unfolding_all rfl)

theorem derivative_1185_5 : e1185.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1184_5) (congrArg (Expr.smartMul e1184) derivative_207_5)).trans (by with_unfolding_all rfl)

theorem derivative_1186_5 : e1186.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1185_5) (congrArg (Expr.smartMul e1185) derivative_63_5)).trans (by with_unfolding_all rfl)

theorem derivative_1187_5 : e1187.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1179_5) (congrArg (Expr.smartMul e1179) derivative_38_5)).trans (by with_unfolding_all rfl)

theorem derivative_1188_5 : e1188.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1160_5) (congrArg (Expr.smartMul e1160) derivative_49_5)).trans (by with_unfolding_all rfl)

theorem derivative_1189_5 : e1189.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1187_5 derivative_1188_5).trans (by with_unfolding_all rfl)

theorem derivative_1190_5 : e1190.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1189_5) (congrArg (Expr.smartMul e1189) derivative_65_5)).trans (by with_unfolding_all rfl)

theorem derivative_1191_5 : e1191.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1186_5 derivative_1190_5).trans (by with_unfolding_all rfl)

theorem derivative_1192_5 : e1192.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1191_5) (congrArg (Expr.smartMul e1191) derivative_71_5)).trans (by with_unfolding_all rfl)

theorem derivative_1193_5 : e1193.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1167_5 derivative_1192_5).trans (by with_unfolding_all rfl)

theorem derivative_1194_5 : e1194.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e217) derivative_1182_5) (congrArg (Expr.smartMul e1182) derivative_217_5)).trans (by with_unfolding_all rfl)

theorem derivative_1195_5 : e1195.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1194_5) (congrArg (Expr.smartMul e1194) derivative_60_5)).trans (by with_unfolding_all rfl)

theorem derivative_1196_5 : e1196.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1175_5) (congrArg (Expr.smartMul e1175) derivative_42_5)).trans (by with_unfolding_all rfl)

theorem derivative_1197_5 : e1197.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1179_5) (congrArg (Expr.smartMul e1179) derivative_26_5)).trans (by with_unfolding_all rfl)

theorem derivative_1198_5 : e1198.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1197_5).trans (by with_unfolding_all rfl)

theorem derivative_1199_5 : e1199.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1196_5 derivative_1198_5).trans (by with_unfolding_all rfl)

theorem derivative_1200_5 : e1200.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1199_5) (congrArg (Expr.smartMul e1199) derivative_61_5)).trans (by with_unfolding_all rfl)

theorem derivative_1201_5 : e1201.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1195_5 derivative_1200_5).trans (by with_unfolding_all rfl)

theorem derivative_1202_5 : e1202.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1201_5) (congrArg (Expr.smartMul e1201) derivative_73_5)).trans (by with_unfolding_all rfl)

theorem derivative_1203_5 : e1203.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_5 derivative_1202_5).trans (by with_unfolding_all rfl)

theorem derivative_1204_5 : e1204.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1201_5) (congrArg (Expr.smartMul e1201) derivative_62_5)).trans (by with_unfolding_all rfl)

theorem derivative_1205_5 : e1205.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1204_5 derivative_1204_5).trans (by with_unfolding_all rfl)

theorem derivative_1206_5 : e1206.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1205_5) (congrArg (Expr.smartMul e1205) derivative_227_5)).trans (by with_unfolding_all rfl)

theorem derivative_1207_5 : e1207.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e225) derivative_1206_5) (congrArg (Expr.smartMul e1206) derivative_225_5)).trans (by with_unfolding_all rfl)

theorem derivative_1208_5 : e1208.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1207_5) (congrArg (Expr.smartMul e1207) derivative_62_5)).trans (by with_unfolding_all rfl)

theorem derivative_1209_5 : e1209.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1201_5) (congrArg (Expr.smartMul e1201) derivative_90_5)).trans (by with_unfolding_all rfl)

theorem derivative_1210_5 : e1210.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_5 derivative_1209_5).trans (by with_unfolding_all rfl)

theorem derivative_1211_5 : e1211.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1210_5) (congrArg (Expr.smartMul e1210) derivative_91_5)).trans (by with_unfolding_all rfl)

theorem derivative_1212_5 : e1212.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1211_5 derivative_1211_5).trans (by with_unfolding_all rfl)

theorem derivative_1213_5 : e1213.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1212_5).trans (by with_unfolding_all rfl)

theorem derivative_1214_5 : e1214.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e222) derivative_1213_5) (congrArg (Expr.smartMul e1213) derivative_222_5)).trans (by with_unfolding_all rfl)

theorem derivative_1215_5 : e1215.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e220) derivative_1214_5) (congrArg (Expr.smartMul e1214) derivative_220_5)).trans (by with_unfolding_all rfl)

theorem derivative_1216_5 : e1216.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1215_5) (congrArg (Expr.smartMul e1215) derivative_126_5)).trans (by with_unfolding_all rfl)

theorem derivative_1217_5 : e1217.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1210_5) (congrArg (Expr.smartMul e1210) derivative_67_5)).trans (by with_unfolding_all rfl)

theorem derivative_1218_5 : e1218.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1217_5) (congrArg (Expr.smartMul e1217) derivative_127_5)).trans (by with_unfolding_all rfl)

theorem derivative_1219_5 : e1219.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1216_5 derivative_1218_5).trans (by with_unfolding_all rfl)

theorem derivative_1220_5 : e1220.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1203_5 derivative_1219_5).trans (by with_unfolding_all rfl)

theorem derivative_1221_5 : e1221.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1220_5) (congrArg (Expr.smartMul e1220) derivative_125_5)).trans (by with_unfolding_all rfl)

theorem derivative_1222_5 : e1222.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1214_5) (congrArg (Expr.smartMul e1214) derivative_101_5)).trans (by with_unfolding_all rfl)

theorem derivative_1223_5 : e1223.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1210_5) (congrArg (Expr.smartMul e1210) derivative_86_5)).trans (by with_unfolding_all rfl)

theorem derivative_1224_5 : e1224.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1223_5).trans (by with_unfolding_all rfl)

theorem derivative_1225_5 : e1225.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1222_5 derivative_1224_5).trans (by with_unfolding_all rfl)

theorem derivative_1226_5 : e1226.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1225_5) (congrArg (Expr.smartMul e1225) derivative_111_5)).trans (by with_unfolding_all rfl)

theorem derivative_1227_5 : e1227.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1210_5) (congrArg (Expr.smartMul e1210) derivative_101_5)).trans (by with_unfolding_all rfl)

theorem derivative_1228_5 : e1228.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1214_5) (congrArg (Expr.smartMul e1214) derivative_86_5)).trans (by with_unfolding_all rfl)

theorem derivative_1229_5 : e1229.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_5 derivative_1228_5).trans (by with_unfolding_all rfl)

theorem derivative_1230_5 : e1230.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1229_5) (congrArg (Expr.smartMul e1229) derivative_104_5)).trans (by with_unfolding_all rfl)

theorem derivative_1231_5 : e1231.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1230_5 derivative_1230_5).trans (by with_unfolding_all rfl)

theorem derivative_1232_5 : e1232.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1231_5).trans (by with_unfolding_all rfl)

theorem derivative_1233_5 : e1233.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e237) derivative_1232_5) (congrArg (Expr.smartMul e1232) derivative_237_5)).trans (by with_unfolding_all rfl)

theorem derivative_1234_5 : e1234.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1233_5) (congrArg (Expr.smartMul e1233) derivative_101_5)).trans (by with_unfolding_all rfl)

theorem derivative_1235_5 : e1235.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1229_5) (congrArg (Expr.smartMul e1229) derivative_86_5)).trans (by with_unfolding_all rfl)

theorem derivative_1236_5 : e1236.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1234_5 derivative_1235_5).trans (by with_unfolding_all rfl)

theorem derivative_1237_5 : e1237.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1236_5) (congrArg (Expr.smartMul e1236) derivative_115_5)).trans (by with_unfolding_all rfl)

theorem derivative_1238_5 : e1238.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1226_5 derivative_1237_5).trans (by with_unfolding_all rfl)

theorem derivative_1239_5 : e1239.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e230) derivative_1238_5) (congrArg (Expr.smartMul e1238) derivative_230_5)).trans (by with_unfolding_all rfl)

theorem derivative_1240_5 : e1240.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1239_5) (congrArg (Expr.smartMul e1239) derivative_122_5)).trans (by with_unfolding_all rfl)

theorem derivative_1241_5 : e1241.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1233_5) (congrArg (Expr.smartMul e1233) derivative_97_5)).trans (by with_unfolding_all rfl)

theorem derivative_1242_5 : e1242.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1214_5) (congrArg (Expr.smartMul e1214) derivative_108_5)).trans (by with_unfolding_all rfl)

theorem derivative_1243_5 : e1243.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1241_5 derivative_1242_5).trans (by with_unfolding_all rfl)

theorem derivative_1244_5 : e1244.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1243_5) (congrArg (Expr.smartMul e1243) derivative_124_5)).trans (by with_unfolding_all rfl)

theorem derivative_1245_5 : e1245.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1240_5 derivative_1244_5).trans (by with_unfolding_all rfl)

theorem derivative_1246_5 : e1246.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1245_5) (congrArg (Expr.smartMul e1245) derivative_129_5)).trans (by with_unfolding_all rfl)

theorem derivative_1247_5 : e1247.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1221_5 derivative_1246_5).trans (by with_unfolding_all rfl)

theorem derivative_1248_5 : e1248.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e240) derivative_1236_5) (congrArg (Expr.smartMul e1236) derivative_240_5)).trans (by with_unfolding_all rfl)

theorem derivative_1249_5 : e1249.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1248_5) (congrArg (Expr.smartMul e1248) derivative_119_5)).trans (by with_unfolding_all rfl)

theorem derivative_1250_5 : e1250.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1229_5) (congrArg (Expr.smartMul e1229) derivative_101_5)).trans (by with_unfolding_all rfl)

theorem derivative_1251_5 : e1251.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1233_5) (congrArg (Expr.smartMul e1233) derivative_86_5)).trans (by with_unfolding_all rfl)

theorem derivative_1252_5 : e1252.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1251_5).trans (by with_unfolding_all rfl)

theorem derivative_1253_5 : e1253.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1250_5 derivative_1252_5).trans (by with_unfolding_all rfl)

theorem derivative_1254_5 : e1254.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1253_5) (congrArg (Expr.smartMul e1253) derivative_120_5)).trans (by with_unfolding_all rfl)

theorem derivative_1255_5 : e1255.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1249_5 derivative_1254_5).trans (by with_unfolding_all rfl)

theorem derivative_1256_5 : e1256.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1255_5) (congrArg (Expr.smartMul e1255) derivative_73_5)).trans (by with_unfolding_all rfl)

theorem derivative_1257_5 : e1257.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_5 derivative_1256_5).trans (by with_unfolding_all rfl)

theorem derivative_1258_5 : e1258.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1255_5) (congrArg (Expr.smartMul e1255) derivative_121_5)).trans (by with_unfolding_all rfl)

theorem derivative_1259_5 : e1259.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1258_5 derivative_1258_5).trans (by with_unfolding_all rfl)

theorem derivative_1260_5 : e1260.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e250) derivative_1259_5) (congrArg (Expr.smartMul e1259) derivative_250_5)).trans (by with_unfolding_all rfl)

theorem derivative_1261_5 : e1261.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1260_5) (congrArg (Expr.smartMul e1260) derivative_248_5)).trans (by with_unfolding_all rfl)

theorem derivative_1262_5 : e1262.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1261_5) (congrArg (Expr.smartMul e1261) derivative_121_5)).trans (by with_unfolding_all rfl)

theorem derivative_1263_5 : e1263.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1255_5) (congrArg (Expr.smartMul e1255) derivative_147_5)).trans (by with_unfolding_all rfl)

theorem derivative_1264_5 : e1264.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_5 derivative_1263_5).trans (by with_unfolding_all rfl)

theorem derivative_1265_5 : e1265.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1264_5) (congrArg (Expr.smartMul e1264) derivative_148_5)).trans (by with_unfolding_all rfl)

theorem derivative_1266_5 : e1266.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1265_5 derivative_1265_5).trans (by with_unfolding_all rfl)

theorem derivative_1267_5 : e1267.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1266_5).trans (by with_unfolding_all rfl)

theorem derivative_1268_5 : e1268.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1267_5) (congrArg (Expr.smartMul e1267) derivative_245_5)).trans (by with_unfolding_all rfl)

theorem derivative_1269_5 : e1269.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1268_5) (congrArg (Expr.smartMul e1268) derivative_243_5)).trans (by with_unfolding_all rfl)

theorem derivative_1270_5 : e1270.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1269_5) (congrArg (Expr.smartMul e1269) derivative_183_5)).trans (by with_unfolding_all rfl)

theorem derivative_1271_5 : e1271.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1264_5) (congrArg (Expr.smartMul e1264) derivative_67_5)).trans (by with_unfolding_all rfl)

theorem derivative_1272_5 : e1272.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1271_5) (congrArg (Expr.smartMul e1271) derivative_184_5)).trans (by with_unfolding_all rfl)

theorem derivative_1273_5 : e1273.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1270_5 derivative_1272_5).trans (by with_unfolding_all rfl)

theorem derivative_1274_5 : e1274.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1257_5 derivative_1273_5).trans (by with_unfolding_all rfl)

theorem derivative_1275_5 : e1275.diff ⟨5, by decide⟩ = e13935 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1274_5) (congrArg (Expr.smartMul e1274) derivative_182_5)).trans (by with_unfolding_all rfl)

theorem derivative_1276_5 : e1276.diff ⟨5, by decide⟩ = e13936 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1268_5) (congrArg (Expr.smartMul e1268) derivative_158_5)).trans (by with_unfolding_all rfl)

theorem derivative_1277_5 : e1277.diff ⟨5, by decide⟩ = e13937 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1264_5) (congrArg (Expr.smartMul e1264) derivative_143_5)).trans (by with_unfolding_all rfl)

theorem derivative_1278_5 : e1278.diff ⟨5, by decide⟩ = e13938 := (congrArg Expr.smartNeg derivative_1277_5).trans (by with_unfolding_all rfl)

theorem derivative_1279_5 : e1279.diff ⟨5, by decide⟩ = e13939 := (congrArg₂ Expr.smartAdd derivative_1276_5 derivative_1278_5).trans (by with_unfolding_all rfl)

theorem derivative_1280_5 : e1280.diff ⟨5, by decide⟩ = e13942 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1279_5) (congrArg (Expr.smartMul e1279) derivative_168_5)).trans (by with_unfolding_all rfl)

theorem derivative_1281_5 : e1281.diff ⟨5, by decide⟩ = e13943 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1264_5) (congrArg (Expr.smartMul e1264) derivative_158_5)).trans (by with_unfolding_all rfl)

theorem derivative_1282_5 : e1282.diff ⟨5, by decide⟩ = e13944 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1268_5) (congrArg (Expr.smartMul e1268) derivative_143_5)).trans (by with_unfolding_all rfl)

theorem derivative_1283_5 : e1283.diff ⟨5, by decide⟩ = e13945 := (congrArg₂ Expr.smartAdd derivative_1281_5 derivative_1282_5).trans (by with_unfolding_all rfl)

theorem derivative_1284_5 : e1284.diff ⟨5, by decide⟩ = e13948 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1283_5) (congrArg (Expr.smartMul e1283) derivative_161_5)).trans (by with_unfolding_all rfl)

theorem derivative_1285_5 : e1285.diff ⟨5, by decide⟩ = e13949 := (congrArg₂ Expr.smartAdd derivative_1284_5 derivative_1284_5).trans (by with_unfolding_all rfl)

theorem derivative_1286_5 : e1286.diff ⟨5, by decide⟩ = e13950 := (congrArg Expr.smartNeg derivative_1285_5).trans (by with_unfolding_all rfl)

theorem derivative_1287_5 : e1287.diff ⟨5, by decide⟩ = e13953 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1286_5) (congrArg (Expr.smartMul e1286) derivative_260_5)).trans (by with_unfolding_all rfl)

theorem derivative_1288_5 : e1288.diff ⟨5, by decide⟩ = e13956 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1287_5) (congrArg (Expr.smartMul e1287) derivative_158_5)).trans (by with_unfolding_all rfl)

theorem derivative_1289_5 : e1289.diff ⟨5, by decide⟩ = e13959 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1283_5) (congrArg (Expr.smartMul e1283) derivative_143_5)).trans (by with_unfolding_all rfl)

theorem derivative_1290_5 : e1290.diff ⟨5, by decide⟩ = e13960 := (congrArg₂ Expr.smartAdd derivative_1288_5 derivative_1289_5).trans (by with_unfolding_all rfl)

theorem derivative_1291_5 : e1291.diff ⟨5, by decide⟩ = e13963 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1290_5) (congrArg (Expr.smartMul e1290) derivative_172_5)).trans (by with_unfolding_all rfl)

theorem derivative_1292_5 : e1292.diff ⟨5, by decide⟩ = e13964 := (congrArg₂ Expr.smartAdd derivative_1280_5 derivative_1291_5).trans (by with_unfolding_all rfl)

theorem derivative_1293_5 : e1293.diff ⟨5, by decide⟩ = e13967 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1292_5) (congrArg (Expr.smartMul e1292) derivative_253_5)).trans (by with_unfolding_all rfl)

theorem derivative_1294_5 : e1294.diff ⟨5, by decide⟩ = e13970 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1293_5) (congrArg (Expr.smartMul e1293) derivative_179_5)).trans (by with_unfolding_all rfl)

theorem derivative_1295_5 : e1295.diff ⟨5, by decide⟩ = e13971 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1287_5) (congrArg (Expr.smartMul e1287) derivative_154_5)).trans (by with_unfolding_all rfl)

theorem derivative_1296_5 : e1296.diff ⟨5, by decide⟩ = e13972 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1268_5) (congrArg (Expr.smartMul e1268) derivative_165_5)).trans (by with_unfolding_all rfl)

theorem derivative_1297_5 : e1297.diff ⟨5, by decide⟩ = e13973 := (congrArg₂ Expr.smartAdd derivative_1295_5 derivative_1296_5).trans (by with_unfolding_all rfl)

theorem derivative_1298_5 : e1298.diff ⟨5, by decide⟩ = e13976 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1297_5) (congrArg (Expr.smartMul e1297) derivative_181_5)).trans (by with_unfolding_all rfl)

theorem derivative_1299_5 : e1299.diff ⟨5, by decide⟩ = e13977 := (congrArg₂ Expr.smartAdd derivative_1294_5 derivative_1298_5).trans (by with_unfolding_all rfl)

theorem derivative_1300_5 : e1300.diff ⟨5, by decide⟩ = e13978 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1299_5) (congrArg (Expr.smartMul e1299) derivative_186_5)).trans (by with_unfolding_all rfl)

theorem derivative_1301_5 : e1301.diff ⟨5, by decide⟩ = e13979 := (congrArg₂ Expr.smartAdd derivative_1275_5 derivative_1300_5).trans (by with_unfolding_all rfl)

theorem derivative_1302_5 : e1302.diff ⟨5, by decide⟩ = e13982 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1290_5) (congrArg (Expr.smartMul e1290) derivative_263_5)).trans (by with_unfolding_all rfl)

theorem derivative_1303_5 : e1303.diff ⟨5, by decide⟩ = e13985 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1302_5) (congrArg (Expr.smartMul e1302) derivative_176_5)).trans (by with_unfolding_all rfl)

theorem derivative_1304_5 : e1304.diff ⟨5, by decide⟩ = e13988 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1283_5) (congrArg (Expr.smartMul e1283) derivative_158_5)).trans (by with_unfolding_all rfl)

theorem derivative_1305_5 : e1305.diff ⟨5, by decide⟩ = e13991 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1287_5) (congrArg (Expr.smartMul e1287) derivative_143_5)).trans (by with_unfolding_all rfl)

theorem derivative_1306_5 : e1306.diff ⟨5, by decide⟩ = e13992 := (congrArg Expr.smartNeg derivative_1305_5).trans (by with_unfolding_all rfl)

theorem derivative_1307_5 : e1307.diff ⟨5, by decide⟩ = e13993 := (congrArg₂ Expr.smartAdd derivative_1304_5 derivative_1306_5).trans (by with_unfolding_all rfl)

theorem derivative_1308_5 : e1308.diff ⟨5, by decide⟩ = e13996 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1307_5) (congrArg (Expr.smartMul e1307) derivative_177_5)).trans (by with_unfolding_all rfl)

theorem derivative_1309_5 : e1309.diff ⟨5, by decide⟩ = e13997 := (congrArg₂ Expr.smartAdd derivative_1303_5 derivative_1308_5).trans (by with_unfolding_all rfl)

theorem derivative_1310_5 : e1310.diff ⟨5, by decide⟩ = e13998 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1309_5) (congrArg (Expr.smartMul e1309) derivative_188_5)).trans (by with_unfolding_all rfl)

theorem derivative_1311_5 : e1311.diff ⟨5, by decide⟩ = e13999 := (congrArg₂ Expr.smartAdd derivative_1301_5 derivative_1310_5).trans (by with_unfolding_all rfl)

theorem derivative_194_6 : e194.diff ⟨6, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_6).trans (by with_unfolding_all rfl)

theorem derivative_1143_6 : e1143.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_6) (congrArg (Expr.smartMul e2) derivative_194_6)).trans (by with_unfolding_all rfl)

theorem derivative_191_6 : e191.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_6) (congrArg (Expr.smartMul e6) derivative_6_6)).trans (by with_unfolding_all rfl)

theorem derivative_192_6 : e192.diff ⟨6, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_6).trans (by with_unfolding_all rfl)

theorem derivative_193_6 : e193.diff ⟨6, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_6).trans (by with_unfolding_all rfl)

theorem derivative_1144_6 : e1144.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1143_6) (congrArg (Expr.smartMul e1143) derivative_193_6)).trans (by with_unfolding_all rfl)

theorem derivative_1145_6 : e1145.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1144_6) (congrArg (Expr.smartMul e1144) derivative_5_6)).trans (by with_unfolding_all rfl)

theorem derivative_1146_6 : e1146.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_6) (congrArg (Expr.smartMul e2) derivative_6_6)).trans (by with_unfolding_all rfl)

theorem derivative_1147_6 : e1147.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1146_6) (congrArg (Expr.smartMul e1146) derivative_7_6)).trans (by with_unfolding_all rfl)

theorem derivative_1148_6 : e1148.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1145_6 derivative_1147_6).trans (by with_unfolding_all rfl)

theorem derivative_1149_6 : e1149.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1148_6) (congrArg (Expr.smartMul e1148) derivative_10_6)).trans (by with_unfolding_all rfl)

theorem derivative_1150_6 : e1150.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1148_6) (congrArg (Expr.smartMul e1148) derivative_8_6)).trans (by with_unfolding_all rfl)

theorem derivative_1151_6 : e1151.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1150_6 derivative_1150_6).trans (by with_unfolding_all rfl)

theorem derivative_203_6 : e203.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_6) (congrArg (Expr.smartMul e30) derivative_13_6)).trans (by with_unfolding_all rfl)

theorem derivative_204_6 : e204.diff ⟨6, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_6).trans (by with_unfolding_all rfl)

theorem derivative_1152_6 : e1152.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1151_6) (congrArg (Expr.smartMul e1151) derivative_204_6)).trans (by with_unfolding_all rfl)

theorem derivative_200_6 : e200.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_6) (congrArg (Expr.smartMul e30) derivative_30_6)).trans (by with_unfolding_all rfl)

theorem derivative_201_6 : e201.diff ⟨6, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_6).trans (by with_unfolding_all rfl)

theorem derivative_202_6 : e202.diff ⟨6, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_6).trans (by with_unfolding_all rfl)

theorem derivative_1153_6 : e1153.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1152_6) (congrArg (Expr.smartMul e1152) derivative_202_6)).trans (by with_unfolding_all rfl)

theorem derivative_1154_6 : e1154.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1153_6) (congrArg (Expr.smartMul e1153) derivative_8_6)).trans (by with_unfolding_all rfl)

theorem derivative_1155_6 : e1155.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1148_6) (congrArg (Expr.smartMul e1148) derivative_31_6)).trans (by with_unfolding_all rfl)

theorem derivative_1156_6 : e1156.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_6 derivative_1155_6).trans (by with_unfolding_all rfl)

theorem derivative_1157_6 : e1157.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1156_6) (congrArg (Expr.smartMul e1156) derivative_32_6)).trans (by with_unfolding_all rfl)

theorem derivative_1158_6 : e1158.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1157_6 derivative_1157_6).trans (by with_unfolding_all rfl)

theorem derivative_1159_6 : e1159.diff ⟨6, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1158_6).trans (by with_unfolding_all rfl)

theorem derivative_1160_6 : e1160.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1159_6) (congrArg (Expr.smartMul e1159) derivative_199_6)).trans (by with_unfolding_all rfl)

theorem derivative_1161_6 : e1161.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1160_6) (congrArg (Expr.smartMul e1160) derivative_197_6)).trans (by with_unfolding_all rfl)

theorem derivative_1162_6 : e1162.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1161_6) (congrArg (Expr.smartMul e1161) derivative_68_6)).trans (by with_unfolding_all rfl)

theorem derivative_1163_6 : e1163.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1156_6) (congrArg (Expr.smartMul e1156) derivative_67_6)).trans (by with_unfolding_all rfl)

theorem derivative_1164_6 : e1164.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1163_6) (congrArg (Expr.smartMul e1163) derivative_69_6)).trans (by with_unfolding_all rfl)

theorem derivative_1165_6 : e1165.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1162_6 derivative_1164_6).trans (by with_unfolding_all rfl)

theorem derivative_1166_6 : e1166.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1149_6 derivative_1165_6).trans (by with_unfolding_all rfl)

theorem derivative_1167_6 : e1167.diff ⟨6, by decide⟩ = e14000 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1166_6) (congrArg (Expr.smartMul e1166) derivative_66_6)).trans (by with_unfolding_all rfl)

theorem derivative_1168_6 : e1168.diff ⟨6, by decide⟩ = e14001 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1160_6) (congrArg (Expr.smartMul e1160) derivative_42_6)).trans (by with_unfolding_all rfl)

theorem derivative_1169_6 : e1169.diff ⟨6, by decide⟩ = e14002 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1156_6) (congrArg (Expr.smartMul e1156) derivative_26_6)).trans (by with_unfolding_all rfl)

theorem derivative_1170_6 : e1170.diff ⟨6, by decide⟩ = e14003 := (congrArg Expr.smartNeg derivative_1169_6).trans (by with_unfolding_all rfl)

theorem derivative_1171_6 : e1171.diff ⟨6, by decide⟩ = e14004 := (congrArg₂ Expr.smartAdd derivative_1168_6 derivative_1170_6).trans (by with_unfolding_all rfl)

theorem derivative_1172_6 : e1172.diff ⟨6, by decide⟩ = e14007 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1171_6) (congrArg (Expr.smartMul e1171) derivative_52_6)).trans (by with_unfolding_all rfl)

theorem derivative_1173_6 : e1173.diff ⟨6, by decide⟩ = e14008 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1156_6) (congrArg (Expr.smartMul e1156) derivative_42_6)).trans (by with_unfolding_all rfl)

theorem derivative_1174_6 : e1174.diff ⟨6, by decide⟩ = e14009 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1160_6) (congrArg (Expr.smartMul e1160) derivative_26_6)).trans (by with_unfolding_all rfl)

theorem derivative_1175_6 : e1175.diff ⟨6, by decide⟩ = e14010 := (congrArg₂ Expr.smartAdd derivative_1173_6 derivative_1174_6).trans (by with_unfolding_all rfl)

theorem derivative_1176_6 : e1176.diff ⟨6, by decide⟩ = e14013 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1175_6) (congrArg (Expr.smartMul e1175) derivative_45_6)).trans (by with_unfolding_all rfl)

theorem derivative_1177_6 : e1177.diff ⟨6, by decide⟩ = e14014 := (congrArg₂ Expr.smartAdd derivative_1176_6 derivative_1176_6).trans (by with_unfolding_all rfl)

theorem derivative_1178_6 : e1178.diff ⟨6, by decide⟩ = e14015 := (congrArg Expr.smartNeg derivative_1177_6).trans (by with_unfolding_all rfl)

theorem derivative_1179_6 : e1179.diff ⟨6, by decide⟩ = e14018 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e214) derivative_1178_6) (congrArg (Expr.smartMul e1178) derivative_214_6)).trans (by with_unfolding_all rfl)

theorem derivative_1180_6 : e1180.diff ⟨6, by decide⟩ = e14021 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1179_6) (congrArg (Expr.smartMul e1179) derivative_42_6)).trans (by with_unfolding_all rfl)

theorem derivative_1181_6 : e1181.diff ⟨6, by decide⟩ = e14024 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1175_6) (congrArg (Expr.smartMul e1175) derivative_26_6)).trans (by with_unfolding_all rfl)

theorem derivative_1182_6 : e1182.diff ⟨6, by decide⟩ = e14025 := (congrArg₂ Expr.smartAdd derivative_1180_6 derivative_1181_6).trans (by with_unfolding_all rfl)

theorem derivative_1183_6 : e1183.diff ⟨6, by decide⟩ = e14028 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1182_6) (congrArg (Expr.smartMul e1182) derivative_56_6)).trans (by with_unfolding_all rfl)

theorem derivative_1184_6 : e1184.diff ⟨6, by decide⟩ = e14029 := (congrArg₂ Expr.smartAdd derivative_1172_6 derivative_1183_6).trans (by with_unfolding_all rfl)

theorem derivative_1185_6 : e1185.diff ⟨6, by decide⟩ = e14032 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1184_6) (congrArg (Expr.smartMul e1184) derivative_207_6)).trans (by with_unfolding_all rfl)

theorem derivative_1186_6 : e1186.diff ⟨6, by decide⟩ = e14035 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1185_6) (congrArg (Expr.smartMul e1185) derivative_63_6)).trans (by with_unfolding_all rfl)

theorem derivative_1187_6 : e1187.diff ⟨6, by decide⟩ = e14036 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1179_6) (congrArg (Expr.smartMul e1179) derivative_38_6)).trans (by with_unfolding_all rfl)

theorem derivative_1188_6 : e1188.diff ⟨6, by decide⟩ = e14037 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1160_6) (congrArg (Expr.smartMul e1160) derivative_49_6)).trans (by with_unfolding_all rfl)

theorem derivative_1189_6 : e1189.diff ⟨6, by decide⟩ = e14038 := (congrArg₂ Expr.smartAdd derivative_1187_6 derivative_1188_6).trans (by with_unfolding_all rfl)

theorem derivative_1190_6 : e1190.diff ⟨6, by decide⟩ = e14041 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1189_6) (congrArg (Expr.smartMul e1189) derivative_65_6)).trans (by with_unfolding_all rfl)

theorem derivative_1191_6 : e1191.diff ⟨6, by decide⟩ = e14042 := (congrArg₂ Expr.smartAdd derivative_1186_6 derivative_1190_6).trans (by with_unfolding_all rfl)

theorem derivative_1192_6 : e1192.diff ⟨6, by decide⟩ = e14043 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1191_6) (congrArg (Expr.smartMul e1191) derivative_71_6)).trans (by with_unfolding_all rfl)

theorem derivative_1193_6 : e1193.diff ⟨6, by decide⟩ = e14044 := (congrArg₂ Expr.smartAdd derivative_1167_6 derivative_1192_6).trans (by with_unfolding_all rfl)

theorem derivative_1194_6 : e1194.diff ⟨6, by decide⟩ = e14047 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e217) derivative_1182_6) (congrArg (Expr.smartMul e1182) derivative_217_6)).trans (by with_unfolding_all rfl)

theorem derivative_1195_6 : e1195.diff ⟨6, by decide⟩ = e14050 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1194_6) (congrArg (Expr.smartMul e1194) derivative_60_6)).trans (by with_unfolding_all rfl)

theorem derivative_1196_6 : e1196.diff ⟨6, by decide⟩ = e14053 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1175_6) (congrArg (Expr.smartMul e1175) derivative_42_6)).trans (by with_unfolding_all rfl)

theorem derivative_1197_6 : e1197.diff ⟨6, by decide⟩ = e14056 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1179_6) (congrArg (Expr.smartMul e1179) derivative_26_6)).trans (by with_unfolding_all rfl)

theorem derivative_1198_6 : e1198.diff ⟨6, by decide⟩ = e14057 := (congrArg Expr.smartNeg derivative_1197_6).trans (by with_unfolding_all rfl)

theorem derivative_1199_6 : e1199.diff ⟨6, by decide⟩ = e14058 := (congrArg₂ Expr.smartAdd derivative_1196_6 derivative_1198_6).trans (by with_unfolding_all rfl)

theorem derivative_1200_6 : e1200.diff ⟨6, by decide⟩ = e14061 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1199_6) (congrArg (Expr.smartMul e1199) derivative_61_6)).trans (by with_unfolding_all rfl)

theorem derivative_1201_6 : e1201.diff ⟨6, by decide⟩ = e14062 := (congrArg₂ Expr.smartAdd derivative_1195_6 derivative_1200_6).trans (by with_unfolding_all rfl)

theorem derivative_1202_6 : e1202.diff ⟨6, by decide⟩ = e14063 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1201_6) (congrArg (Expr.smartMul e1201) derivative_73_6)).trans (by with_unfolding_all rfl)

theorem derivative_1203_6 : e1203.diff ⟨6, by decide⟩ = e14064 := (congrArg₂ Expr.smartAdd derivative_1193_6 derivative_1202_6).trans (by with_unfolding_all rfl)

theorem derivative_1204_6 : e1204.diff ⟨6, by decide⟩ = e14067 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1201_6) (congrArg (Expr.smartMul e1201) derivative_62_6)).trans (by with_unfolding_all rfl)

theorem derivative_1205_6 : e1205.diff ⟨6, by decide⟩ = e14068 := (congrArg₂ Expr.smartAdd derivative_1204_6 derivative_1204_6).trans (by with_unfolding_all rfl)

theorem derivative_1206_6 : e1206.diff ⟨6, by decide⟩ = e14071 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1205_6) (congrArg (Expr.smartMul e1205) derivative_227_6)).trans (by with_unfolding_all rfl)

theorem derivative_1207_6 : e1207.diff ⟨6, by decide⟩ = e14074 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e225) derivative_1206_6) (congrArg (Expr.smartMul e1206) derivative_225_6)).trans (by with_unfolding_all rfl)

theorem derivative_1208_6 : e1208.diff ⟨6, by decide⟩ = e14077 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1207_6) (congrArg (Expr.smartMul e1207) derivative_62_6)).trans (by with_unfolding_all rfl)

theorem derivative_1209_6 : e1209.diff ⟨6, by decide⟩ = e14080 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1201_6) (congrArg (Expr.smartMul e1201) derivative_90_6)).trans (by with_unfolding_all rfl)

theorem derivative_1210_6 : e1210.diff ⟨6, by decide⟩ = e14081 := (congrArg₂ Expr.smartAdd derivative_1208_6 derivative_1209_6).trans (by with_unfolding_all rfl)

theorem derivative_1211_6 : e1211.diff ⟨6, by decide⟩ = e14084 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1210_6) (congrArg (Expr.smartMul e1210) derivative_91_6)).trans (by with_unfolding_all rfl)

theorem derivative_1212_6 : e1212.diff ⟨6, by decide⟩ = e14085 := (congrArg₂ Expr.smartAdd derivative_1211_6 derivative_1211_6).trans (by with_unfolding_all rfl)

theorem derivative_1213_6 : e1213.diff ⟨6, by decide⟩ = e14086 := (congrArg Expr.smartNeg derivative_1212_6).trans (by with_unfolding_all rfl)

theorem derivative_1214_6 : e1214.diff ⟨6, by decide⟩ = e14089 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e222) derivative_1213_6) (congrArg (Expr.smartMul e1213) derivative_222_6)).trans (by with_unfolding_all rfl)

theorem derivative_1215_6 : e1215.diff ⟨6, by decide⟩ = e14092 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e220) derivative_1214_6) (congrArg (Expr.smartMul e1214) derivative_220_6)).trans (by with_unfolding_all rfl)

theorem derivative_1216_6 : e1216.diff ⟨6, by decide⟩ = e14095 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1215_6) (congrArg (Expr.smartMul e1215) derivative_126_6)).trans (by with_unfolding_all rfl)

theorem derivative_1217_6 : e1217.diff ⟨6, by decide⟩ = e14096 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1210_6) (congrArg (Expr.smartMul e1210) derivative_67_6)).trans (by with_unfolding_all rfl)

theorem derivative_1218_6 : e1218.diff ⟨6, by decide⟩ = e14099 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1217_6) (congrArg (Expr.smartMul e1217) derivative_127_6)).trans (by with_unfolding_all rfl)

theorem derivative_1219_6 : e1219.diff ⟨6, by decide⟩ = e14100 := (congrArg₂ Expr.smartAdd derivative_1216_6 derivative_1218_6).trans (by with_unfolding_all rfl)

theorem derivative_1220_6 : e1220.diff ⟨6, by decide⟩ = e14101 := (congrArg₂ Expr.smartAdd derivative_1203_6 derivative_1219_6).trans (by with_unfolding_all rfl)

theorem derivative_1221_6 : e1221.diff ⟨6, by decide⟩ = e14104 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1220_6) (congrArg (Expr.smartMul e1220) derivative_125_6)).trans (by with_unfolding_all rfl)

theorem derivative_1222_6 : e1222.diff ⟨6, by decide⟩ = e14105 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1214_6) (congrArg (Expr.smartMul e1214) derivative_101_6)).trans (by with_unfolding_all rfl)

theorem derivative_1223_6 : e1223.diff ⟨6, by decide⟩ = e14106 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1210_6) (congrArg (Expr.smartMul e1210) derivative_86_6)).trans (by with_unfolding_all rfl)

theorem derivative_1224_6 : e1224.diff ⟨6, by decide⟩ = e14107 := (congrArg Expr.smartNeg derivative_1223_6).trans (by with_unfolding_all rfl)

theorem derivative_1225_6 : e1225.diff ⟨6, by decide⟩ = e14108 := (congrArg₂ Expr.smartAdd derivative_1222_6 derivative_1224_6).trans (by with_unfolding_all rfl)

theorem derivative_1226_6 : e1226.diff ⟨6, by decide⟩ = e14111 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1225_6) (congrArg (Expr.smartMul e1225) derivative_111_6)).trans (by with_unfolding_all rfl)

theorem derivative_1227_6 : e1227.diff ⟨6, by decide⟩ = e14112 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1210_6) (congrArg (Expr.smartMul e1210) derivative_101_6)).trans (by with_unfolding_all rfl)

theorem derivative_1228_6 : e1228.diff ⟨6, by decide⟩ = e14113 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1214_6) (congrArg (Expr.smartMul e1214) derivative_86_6)).trans (by with_unfolding_all rfl)

theorem derivative_1229_6 : e1229.diff ⟨6, by decide⟩ = e14114 := (congrArg₂ Expr.smartAdd derivative_1227_6 derivative_1228_6).trans (by with_unfolding_all rfl)

theorem derivative_1230_6 : e1230.diff ⟨6, by decide⟩ = e14117 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1229_6) (congrArg (Expr.smartMul e1229) derivative_104_6)).trans (by with_unfolding_all rfl)

theorem derivative_1231_6 : e1231.diff ⟨6, by decide⟩ = e14118 := (congrArg₂ Expr.smartAdd derivative_1230_6 derivative_1230_6).trans (by with_unfolding_all rfl)

theorem derivative_1232_6 : e1232.diff ⟨6, by decide⟩ = e14119 := (congrArg Expr.smartNeg derivative_1231_6).trans (by with_unfolding_all rfl)

theorem derivative_1233_6 : e1233.diff ⟨6, by decide⟩ = e14122 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e237) derivative_1232_6) (congrArg (Expr.smartMul e1232) derivative_237_6)).trans (by with_unfolding_all rfl)

theorem derivative_1234_6 : e1234.diff ⟨6, by decide⟩ = e14123 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1233_6) (congrArg (Expr.smartMul e1233) derivative_101_6)).trans (by with_unfolding_all rfl)

theorem derivative_1235_6 : e1235.diff ⟨6, by decide⟩ = e14124 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1229_6) (congrArg (Expr.smartMul e1229) derivative_86_6)).trans (by with_unfolding_all rfl)

theorem derivative_1236_6 : e1236.diff ⟨6, by decide⟩ = e14125 := (congrArg₂ Expr.smartAdd derivative_1234_6 derivative_1235_6).trans (by with_unfolding_all rfl)

theorem derivative_1237_6 : e1237.diff ⟨6, by decide⟩ = e14128 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1236_6) (congrArg (Expr.smartMul e1236) derivative_115_6)).trans (by with_unfolding_all rfl)

theorem derivative_1238_6 : e1238.diff ⟨6, by decide⟩ = e14129 := (congrArg₂ Expr.smartAdd derivative_1226_6 derivative_1237_6).trans (by with_unfolding_all rfl)

theorem derivative_1239_6 : e1239.diff ⟨6, by decide⟩ = e14132 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e230) derivative_1238_6) (congrArg (Expr.smartMul e1238) derivative_230_6)).trans (by with_unfolding_all rfl)

theorem derivative_1240_6 : e1240.diff ⟨6, by decide⟩ = e14135 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1239_6) (congrArg (Expr.smartMul e1239) derivative_122_6)).trans (by with_unfolding_all rfl)

theorem derivative_1241_6 : e1241.diff ⟨6, by decide⟩ = e14138 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1233_6) (congrArg (Expr.smartMul e1233) derivative_97_6)).trans (by with_unfolding_all rfl)

theorem derivative_1242_6 : e1242.diff ⟨6, by decide⟩ = e14141 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1214_6) (congrArg (Expr.smartMul e1214) derivative_108_6)).trans (by with_unfolding_all rfl)

theorem derivative_1243_6 : e1243.diff ⟨6, by decide⟩ = e14142 := (congrArg₂ Expr.smartAdd derivative_1241_6 derivative_1242_6).trans (by with_unfolding_all rfl)

theorem derivative_1244_6 : e1244.diff ⟨6, by decide⟩ = e14145 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1243_6) (congrArg (Expr.smartMul e1243) derivative_124_6)).trans (by with_unfolding_all rfl)

theorem derivative_1245_6 : e1245.diff ⟨6, by decide⟩ = e14146 := (congrArg₂ Expr.smartAdd derivative_1240_6 derivative_1244_6).trans (by with_unfolding_all rfl)

theorem derivative_1246_6 : e1246.diff ⟨6, by decide⟩ = e14149 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1245_6) (congrArg (Expr.smartMul e1245) derivative_129_6)).trans (by with_unfolding_all rfl)

theorem derivative_1247_6 : e1247.diff ⟨6, by decide⟩ = e14150 := (congrArg₂ Expr.smartAdd derivative_1221_6 derivative_1246_6).trans (by with_unfolding_all rfl)

theorem derivative_1248_6 : e1248.diff ⟨6, by decide⟩ = e14153 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e240) derivative_1236_6) (congrArg (Expr.smartMul e1236) derivative_240_6)).trans (by with_unfolding_all rfl)

theorem derivative_1249_6 : e1249.diff ⟨6, by decide⟩ = e14156 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1248_6) (congrArg (Expr.smartMul e1248) derivative_119_6)).trans (by with_unfolding_all rfl)

theorem derivative_1250_6 : e1250.diff ⟨6, by decide⟩ = e14157 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1229_6) (congrArg (Expr.smartMul e1229) derivative_101_6)).trans (by with_unfolding_all rfl)

theorem derivative_1251_6 : e1251.diff ⟨6, by decide⟩ = e14158 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1233_6) (congrArg (Expr.smartMul e1233) derivative_86_6)).trans (by with_unfolding_all rfl)

theorem derivative_1252_6 : e1252.diff ⟨6, by decide⟩ = e14159 := (congrArg Expr.smartNeg derivative_1251_6).trans (by with_unfolding_all rfl)

theorem derivative_1253_6 : e1253.diff ⟨6, by decide⟩ = e14160 := (congrArg₂ Expr.smartAdd derivative_1250_6 derivative_1252_6).trans (by with_unfolding_all rfl)

theorem derivative_1254_6 : e1254.diff ⟨6, by decide⟩ = e14163 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1253_6) (congrArg (Expr.smartMul e1253) derivative_120_6)).trans (by with_unfolding_all rfl)

theorem derivative_1255_6 : e1255.diff ⟨6, by decide⟩ = e14164 := (congrArg₂ Expr.smartAdd derivative_1249_6 derivative_1254_6).trans (by with_unfolding_all rfl)

theorem derivative_1256_6 : e1256.diff ⟨6, by decide⟩ = e14165 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1255_6) (congrArg (Expr.smartMul e1255) derivative_73_6)).trans (by with_unfolding_all rfl)

theorem derivative_1257_6 : e1257.diff ⟨6, by decide⟩ = e14166 := (congrArg₂ Expr.smartAdd derivative_1247_6 derivative_1256_6).trans (by with_unfolding_all rfl)

theorem derivative_1258_6 : e1258.diff ⟨6, by decide⟩ = e14169 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1255_6) (congrArg (Expr.smartMul e1255) derivative_121_6)).trans (by with_unfolding_all rfl)

theorem derivative_1259_6 : e1259.diff ⟨6, by decide⟩ = e14170 := (congrArg₂ Expr.smartAdd derivative_1258_6 derivative_1258_6).trans (by with_unfolding_all rfl)

theorem derivative_1260_6 : e1260.diff ⟨6, by decide⟩ = e14173 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e250) derivative_1259_6) (congrArg (Expr.smartMul e1259) derivative_250_6)).trans (by with_unfolding_all rfl)

theorem derivative_1261_6 : e1261.diff ⟨6, by decide⟩ = e14176 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1260_6) (congrArg (Expr.smartMul e1260) derivative_248_6)).trans (by with_unfolding_all rfl)

theorem derivative_1262_6 : e1262.diff ⟨6, by decide⟩ = e14179 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1261_6) (congrArg (Expr.smartMul e1261) derivative_121_6)).trans (by with_unfolding_all rfl)

theorem derivative_1263_6 : e1263.diff ⟨6, by decide⟩ = e14182 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1255_6) (congrArg (Expr.smartMul e1255) derivative_147_6)).trans (by with_unfolding_all rfl)

theorem derivative_1264_6 : e1264.diff ⟨6, by decide⟩ = e14183 := (congrArg₂ Expr.smartAdd derivative_1262_6 derivative_1263_6).trans (by with_unfolding_all rfl)

theorem derivative_1265_6 : e1265.diff ⟨6, by decide⟩ = e14186 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1264_6) (congrArg (Expr.smartMul e1264) derivative_148_6)).trans (by with_unfolding_all rfl)

theorem derivative_1266_6 : e1266.diff ⟨6, by decide⟩ = e14187 := (congrArg₂ Expr.smartAdd derivative_1265_6 derivative_1265_6).trans (by with_unfolding_all rfl)

theorem derivative_1267_6 : e1267.diff ⟨6, by decide⟩ = e14188 := (congrArg Expr.smartNeg derivative_1266_6).trans (by with_unfolding_all rfl)

theorem derivative_1268_6 : e1268.diff ⟨6, by decide⟩ = e14191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1267_6) (congrArg (Expr.smartMul e1267) derivative_245_6)).trans (by with_unfolding_all rfl)

theorem derivative_1269_6 : e1269.diff ⟨6, by decide⟩ = e14194 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1268_6) (congrArg (Expr.smartMul e1268) derivative_243_6)).trans (by with_unfolding_all rfl)

theorem derivative_1270_6 : e1270.diff ⟨6, by decide⟩ = e14197 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1269_6) (congrArg (Expr.smartMul e1269) derivative_183_6)).trans (by with_unfolding_all rfl)

theorem derivative_1271_6 : e1271.diff ⟨6, by decide⟩ = e14198 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1264_6) (congrArg (Expr.smartMul e1264) derivative_67_6)).trans (by with_unfolding_all rfl)

theorem derivative_1272_6 : e1272.diff ⟨6, by decide⟩ = e14201 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1271_6) (congrArg (Expr.smartMul e1271) derivative_184_6)).trans (by with_unfolding_all rfl)

theorem derivative_1273_6 : e1273.diff ⟨6, by decide⟩ = e14202 := (congrArg₂ Expr.smartAdd derivative_1270_6 derivative_1272_6).trans (by with_unfolding_all rfl)

theorem derivative_1274_6 : e1274.diff ⟨6, by decide⟩ = e14203 := (congrArg₂ Expr.smartAdd derivative_1257_6 derivative_1273_6).trans (by with_unfolding_all rfl)

theorem derivative_1275_6 : e1275.diff ⟨6, by decide⟩ = e14206 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1274_6) (congrArg (Expr.smartMul e1274) derivative_182_6)).trans (by with_unfolding_all rfl)

theorem derivative_1276_6 : e1276.diff ⟨6, by decide⟩ = e14207 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1268_6) (congrArg (Expr.smartMul e1268) derivative_158_6)).trans (by with_unfolding_all rfl)

theorem derivative_1277_6 : e1277.diff ⟨6, by decide⟩ = e14208 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1264_6) (congrArg (Expr.smartMul e1264) derivative_143_6)).trans (by with_unfolding_all rfl)

theorem derivative_1278_6 : e1278.diff ⟨6, by decide⟩ = e14209 := (congrArg Expr.smartNeg derivative_1277_6).trans (by with_unfolding_all rfl)

theorem derivative_1279_6 : e1279.diff ⟨6, by decide⟩ = e14210 := (congrArg₂ Expr.smartAdd derivative_1276_6 derivative_1278_6).trans (by with_unfolding_all rfl)

theorem derivative_1280_6 : e1280.diff ⟨6, by decide⟩ = e14213 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1279_6) (congrArg (Expr.smartMul e1279) derivative_168_6)).trans (by with_unfolding_all rfl)

theorem derivative_1281_6 : e1281.diff ⟨6, by decide⟩ = e14214 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1264_6) (congrArg (Expr.smartMul e1264) derivative_158_6)).trans (by with_unfolding_all rfl)

theorem derivative_1282_6 : e1282.diff ⟨6, by decide⟩ = e14215 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1268_6) (congrArg (Expr.smartMul e1268) derivative_143_6)).trans (by with_unfolding_all rfl)

theorem derivative_1283_6 : e1283.diff ⟨6, by decide⟩ = e14216 := (congrArg₂ Expr.smartAdd derivative_1281_6 derivative_1282_6).trans (by with_unfolding_all rfl)

theorem derivative_1284_6 : e1284.diff ⟨6, by decide⟩ = e14219 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1283_6) (congrArg (Expr.smartMul e1283) derivative_161_6)).trans (by with_unfolding_all rfl)

theorem derivative_1285_6 : e1285.diff ⟨6, by decide⟩ = e14220 := (congrArg₂ Expr.smartAdd derivative_1284_6 derivative_1284_6).trans (by with_unfolding_all rfl)

theorem derivative_1286_6 : e1286.diff ⟨6, by decide⟩ = e14221 := (congrArg Expr.smartNeg derivative_1285_6).trans (by with_unfolding_all rfl)

theorem derivative_1287_6 : e1287.diff ⟨6, by decide⟩ = e14224 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1286_6) (congrArg (Expr.smartMul e1286) derivative_260_6)).trans (by with_unfolding_all rfl)

theorem derivative_1288_6 : e1288.diff ⟨6, by decide⟩ = e14225 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1287_6) (congrArg (Expr.smartMul e1287) derivative_158_6)).trans (by with_unfolding_all rfl)

theorem derivative_1289_6 : e1289.diff ⟨6, by decide⟩ = e14226 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1283_6) (congrArg (Expr.smartMul e1283) derivative_143_6)).trans (by with_unfolding_all rfl)

theorem derivative_1290_6 : e1290.diff ⟨6, by decide⟩ = e14227 := (congrArg₂ Expr.smartAdd derivative_1288_6 derivative_1289_6).trans (by with_unfolding_all rfl)

theorem derivative_1291_6 : e1291.diff ⟨6, by decide⟩ = e14230 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1290_6) (congrArg (Expr.smartMul e1290) derivative_172_6)).trans (by with_unfolding_all rfl)

theorem derivative_1292_6 : e1292.diff ⟨6, by decide⟩ = e14231 := (congrArg₂ Expr.smartAdd derivative_1280_6 derivative_1291_6).trans (by with_unfolding_all rfl)

theorem derivative_1293_6 : e1293.diff ⟨6, by decide⟩ = e14234 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1292_6) (congrArg (Expr.smartMul e1292) derivative_253_6)).trans (by with_unfolding_all rfl)

theorem derivative_1294_6 : e1294.diff ⟨6, by decide⟩ = e14237 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1293_6) (congrArg (Expr.smartMul e1293) derivative_179_6)).trans (by with_unfolding_all rfl)

theorem derivative_1295_6 : e1295.diff ⟨6, by decide⟩ = e14240 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1287_6) (congrArg (Expr.smartMul e1287) derivative_154_6)).trans (by with_unfolding_all rfl)

theorem derivative_1296_6 : e1296.diff ⟨6, by decide⟩ = e14243 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1268_6) (congrArg (Expr.smartMul e1268) derivative_165_6)).trans (by with_unfolding_all rfl)

theorem derivative_1297_6 : e1297.diff ⟨6, by decide⟩ = e14244 := (congrArg₂ Expr.smartAdd derivative_1295_6 derivative_1296_6).trans (by with_unfolding_all rfl)

theorem derivative_1298_6 : e1298.diff ⟨6, by decide⟩ = e14247 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1297_6) (congrArg (Expr.smartMul e1297) derivative_181_6)).trans (by with_unfolding_all rfl)

theorem derivative_1299_6 : e1299.diff ⟨6, by decide⟩ = e14248 := (congrArg₂ Expr.smartAdd derivative_1294_6 derivative_1298_6).trans (by with_unfolding_all rfl)

theorem derivative_1300_6 : e1300.diff ⟨6, by decide⟩ = e14251 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1299_6) (congrArg (Expr.smartMul e1299) derivative_186_6)).trans (by with_unfolding_all rfl)

theorem derivative_1301_6 : e1301.diff ⟨6, by decide⟩ = e14252 := (congrArg₂ Expr.smartAdd derivative_1275_6 derivative_1300_6).trans (by with_unfolding_all rfl)

theorem derivative_1302_6 : e1302.diff ⟨6, by decide⟩ = e14255 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1290_6) (congrArg (Expr.smartMul e1290) derivative_263_6)).trans (by with_unfolding_all rfl)

theorem derivative_1303_6 : e1303.diff ⟨6, by decide⟩ = e14258 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1302_6) (congrArg (Expr.smartMul e1302) derivative_176_6)).trans (by with_unfolding_all rfl)

theorem derivative_1304_6 : e1304.diff ⟨6, by decide⟩ = e14259 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1283_6) (congrArg (Expr.smartMul e1283) derivative_158_6)).trans (by with_unfolding_all rfl)

theorem derivative_1305_6 : e1305.diff ⟨6, by decide⟩ = e14260 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1287_6) (congrArg (Expr.smartMul e1287) derivative_143_6)).trans (by with_unfolding_all rfl)

theorem derivative_1306_6 : e1306.diff ⟨6, by decide⟩ = e14261 := (congrArg Expr.smartNeg derivative_1305_6).trans (by with_unfolding_all rfl)

theorem derivative_1307_6 : e1307.diff ⟨6, by decide⟩ = e14262 := (congrArg₂ Expr.smartAdd derivative_1304_6 derivative_1306_6).trans (by with_unfolding_all rfl)

theorem derivative_1308_6 : e1308.diff ⟨6, by decide⟩ = e14265 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1307_6) (congrArg (Expr.smartMul e1307) derivative_177_6)).trans (by with_unfolding_all rfl)

theorem derivative_1309_6 : e1309.diff ⟨6, by decide⟩ = e14266 := (congrArg₂ Expr.smartAdd derivative_1303_6 derivative_1308_6).trans (by with_unfolding_all rfl)

theorem derivative_1310_6 : e1310.diff ⟨6, by decide⟩ = e14267 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1309_6) (congrArg (Expr.smartMul e1309) derivative_188_6)).trans (by with_unfolding_all rfl)

theorem derivative_1311_6 : e1311.diff ⟨6, by decide⟩ = e14268 := (congrArg₂ Expr.smartAdd derivative_1301_6 derivative_1310_6).trans (by with_unfolding_all rfl)

theorem derivative_194_7 : e194.diff ⟨7, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_7).trans (by with_unfolding_all rfl)

theorem derivative_1143_7 : e1143.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_7) (congrArg (Expr.smartMul e2) derivative_194_7)).trans (by with_unfolding_all rfl)

theorem derivative_191_7 : e191.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_7) (congrArg (Expr.smartMul e6) derivative_6_7)).trans (by with_unfolding_all rfl)

theorem derivative_192_7 : e192.diff ⟨7, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_7).trans (by with_unfolding_all rfl)

theorem derivative_193_7 : e193.diff ⟨7, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_7).trans (by with_unfolding_all rfl)

theorem derivative_1144_7 : e1144.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1143_7) (congrArg (Expr.smartMul e1143) derivative_193_7)).trans (by with_unfolding_all rfl)

theorem derivative_1145_7 : e1145.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1144_7) (congrArg (Expr.smartMul e1144) derivative_5_7)).trans (by with_unfolding_all rfl)

theorem derivative_1146_7 : e1146.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_7) (congrArg (Expr.smartMul e2) derivative_6_7)).trans (by with_unfolding_all rfl)

theorem derivative_1147_7 : e1147.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1146_7) (congrArg (Expr.smartMul e1146) derivative_7_7)).trans (by with_unfolding_all rfl)

theorem derivative_1148_7 : e1148.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1145_7 derivative_1147_7).trans (by with_unfolding_all rfl)

theorem derivative_1149_7 : e1149.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1148_7) (congrArg (Expr.smartMul e1148) derivative_10_7)).trans (by with_unfolding_all rfl)

theorem derivative_1150_7 : e1150.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1148_7) (congrArg (Expr.smartMul e1148) derivative_8_7)).trans (by with_unfolding_all rfl)

theorem derivative_1151_7 : e1151.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1150_7 derivative_1150_7).trans (by with_unfolding_all rfl)

theorem derivative_203_7 : e203.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_7) (congrArg (Expr.smartMul e30) derivative_13_7)).trans (by with_unfolding_all rfl)

theorem derivative_204_7 : e204.diff ⟨7, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_7).trans (by with_unfolding_all rfl)

theorem derivative_1152_7 : e1152.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1151_7) (congrArg (Expr.smartMul e1151) derivative_204_7)).trans (by with_unfolding_all rfl)

theorem derivative_200_7 : e200.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_7) (congrArg (Expr.smartMul e30) derivative_30_7)).trans (by with_unfolding_all rfl)

theorem derivative_201_7 : e201.diff ⟨7, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_7).trans (by with_unfolding_all rfl)

theorem derivative_202_7 : e202.diff ⟨7, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_7).trans (by with_unfolding_all rfl)

theorem derivative_1153_7 : e1153.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1152_7) (congrArg (Expr.smartMul e1152) derivative_202_7)).trans (by with_unfolding_all rfl)

theorem derivative_1154_7 : e1154.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1153_7) (congrArg (Expr.smartMul e1153) derivative_8_7)).trans (by with_unfolding_all rfl)

theorem derivative_1155_7 : e1155.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1148_7) (congrArg (Expr.smartMul e1148) derivative_31_7)).trans (by with_unfolding_all rfl)

theorem derivative_1156_7 : e1156.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_7 derivative_1155_7).trans (by with_unfolding_all rfl)

theorem derivative_1157_7 : e1157.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1156_7) (congrArg (Expr.smartMul e1156) derivative_32_7)).trans (by with_unfolding_all rfl)

theorem derivative_1158_7 : e1158.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1157_7 derivative_1157_7).trans (by with_unfolding_all rfl)

theorem derivative_1159_7 : e1159.diff ⟨7, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1158_7).trans (by with_unfolding_all rfl)

theorem derivative_1160_7 : e1160.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1159_7) (congrArg (Expr.smartMul e1159) derivative_199_7)).trans (by with_unfolding_all rfl)

theorem derivative_1161_7 : e1161.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1160_7) (congrArg (Expr.smartMul e1160) derivative_197_7)).trans (by with_unfolding_all rfl)

theorem derivative_1162_7 : e1162.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1161_7) (congrArg (Expr.smartMul e1161) derivative_68_7)).trans (by with_unfolding_all rfl)

theorem derivative_1163_7 : e1163.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1156_7) (congrArg (Expr.smartMul e1156) derivative_67_7)).trans (by with_unfolding_all rfl)

theorem derivative_1164_7 : e1164.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1163_7) (congrArg (Expr.smartMul e1163) derivative_69_7)).trans (by with_unfolding_all rfl)

theorem derivative_1165_7 : e1165.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1162_7 derivative_1164_7).trans (by with_unfolding_all rfl)

theorem derivative_1166_7 : e1166.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1149_7 derivative_1165_7).trans (by with_unfolding_all rfl)

theorem derivative_1167_7 : e1167.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1166_7) (congrArg (Expr.smartMul e1166) derivative_66_7)).trans (by with_unfolding_all rfl)

theorem derivative_1168_7 : e1168.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1160_7) (congrArg (Expr.smartMul e1160) derivative_42_7)).trans (by with_unfolding_all rfl)

theorem derivative_1169_7 : e1169.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1156_7) (congrArg (Expr.smartMul e1156) derivative_26_7)).trans (by with_unfolding_all rfl)

theorem derivative_1170_7 : e1170.diff ⟨7, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1169_7).trans (by with_unfolding_all rfl)

theorem derivative_1171_7 : e1171.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1168_7 derivative_1170_7).trans (by with_unfolding_all rfl)

theorem derivative_1172_7 : e1172.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1171_7) (congrArg (Expr.smartMul e1171) derivative_52_7)).trans (by with_unfolding_all rfl)

theorem derivative_1173_7 : e1173.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1156_7) (congrArg (Expr.smartMul e1156) derivative_42_7)).trans (by with_unfolding_all rfl)

theorem derivative_1174_7 : e1174.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1160_7) (congrArg (Expr.smartMul e1160) derivative_26_7)).trans (by with_unfolding_all rfl)

theorem derivative_1175_7 : e1175.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_7 derivative_1174_7).trans (by with_unfolding_all rfl)

theorem derivative_1176_7 : e1176.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1175_7) (congrArg (Expr.smartMul e1175) derivative_45_7)).trans (by with_unfolding_all rfl)

theorem derivative_1177_7 : e1177.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1176_7 derivative_1176_7).trans (by with_unfolding_all rfl)

theorem derivative_1178_7 : e1178.diff ⟨7, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1177_7).trans (by with_unfolding_all rfl)

theorem derivative_1179_7 : e1179.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e214) derivative_1178_7) (congrArg (Expr.smartMul e1178) derivative_214_7)).trans (by with_unfolding_all rfl)

theorem derivative_1180_7 : e1180.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1179_7) (congrArg (Expr.smartMul e1179) derivative_42_7)).trans (by with_unfolding_all rfl)

theorem derivative_1181_7 : e1181.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1175_7) (congrArg (Expr.smartMul e1175) derivative_26_7)).trans (by with_unfolding_all rfl)

theorem derivative_1182_7 : e1182.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1180_7 derivative_1181_7).trans (by with_unfolding_all rfl)

theorem derivative_1183_7 : e1183.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1182_7) (congrArg (Expr.smartMul e1182) derivative_56_7)).trans (by with_unfolding_all rfl)

theorem derivative_1184_7 : e1184.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1172_7 derivative_1183_7).trans (by with_unfolding_all rfl)

theorem derivative_1185_7 : e1185.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1184_7) (congrArg (Expr.smartMul e1184) derivative_207_7)).trans (by with_unfolding_all rfl)

theorem derivative_1186_7 : e1186.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1185_7) (congrArg (Expr.smartMul e1185) derivative_63_7)).trans (by with_unfolding_all rfl)

theorem derivative_1187_7 : e1187.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1179_7) (congrArg (Expr.smartMul e1179) derivative_38_7)).trans (by with_unfolding_all rfl)

theorem derivative_1188_7 : e1188.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1160_7) (congrArg (Expr.smartMul e1160) derivative_49_7)).trans (by with_unfolding_all rfl)

theorem derivative_1189_7 : e1189.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1187_7 derivative_1188_7).trans (by with_unfolding_all rfl)

theorem derivative_1190_7 : e1190.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1189_7) (congrArg (Expr.smartMul e1189) derivative_65_7)).trans (by with_unfolding_all rfl)

theorem derivative_1191_7 : e1191.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1186_7 derivative_1190_7).trans (by with_unfolding_all rfl)

theorem derivative_1192_7 : e1192.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1191_7) (congrArg (Expr.smartMul e1191) derivative_71_7)).trans (by with_unfolding_all rfl)

theorem derivative_1193_7 : e1193.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1167_7 derivative_1192_7).trans (by with_unfolding_all rfl)

theorem derivative_1194_7 : e1194.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e217) derivative_1182_7) (congrArg (Expr.smartMul e1182) derivative_217_7)).trans (by with_unfolding_all rfl)

theorem derivative_1195_7 : e1195.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1194_7) (congrArg (Expr.smartMul e1194) derivative_60_7)).trans (by with_unfolding_all rfl)

theorem derivative_1196_7 : e1196.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1175_7) (congrArg (Expr.smartMul e1175) derivative_42_7)).trans (by with_unfolding_all rfl)

theorem derivative_1197_7 : e1197.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1179_7) (congrArg (Expr.smartMul e1179) derivative_26_7)).trans (by with_unfolding_all rfl)

theorem derivative_1198_7 : e1198.diff ⟨7, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1197_7).trans (by with_unfolding_all rfl)

theorem derivative_1199_7 : e1199.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1196_7 derivative_1198_7).trans (by with_unfolding_all rfl)

theorem derivative_1200_7 : e1200.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1199_7) (congrArg (Expr.smartMul e1199) derivative_61_7)).trans (by with_unfolding_all rfl)

theorem derivative_1201_7 : e1201.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1195_7 derivative_1200_7).trans (by with_unfolding_all rfl)

theorem derivative_1202_7 : e1202.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1201_7) (congrArg (Expr.smartMul e1201) derivative_73_7)).trans (by with_unfolding_all rfl)

theorem derivative_1203_7 : e1203.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_7 derivative_1202_7).trans (by with_unfolding_all rfl)

theorem derivative_1204_7 : e1204.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1201_7) (congrArg (Expr.smartMul e1201) derivative_62_7)).trans (by with_unfolding_all rfl)

theorem derivative_1205_7 : e1205.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1204_7 derivative_1204_7).trans (by with_unfolding_all rfl)

theorem derivative_1206_7 : e1206.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1205_7) (congrArg (Expr.smartMul e1205) derivative_227_7)).trans (by with_unfolding_all rfl)

theorem derivative_1207_7 : e1207.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e225) derivative_1206_7) (congrArg (Expr.smartMul e1206) derivative_225_7)).trans (by with_unfolding_all rfl)

theorem derivative_1208_7 : e1208.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1207_7) (congrArg (Expr.smartMul e1207) derivative_62_7)).trans (by with_unfolding_all rfl)

theorem derivative_1209_7 : e1209.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1201_7) (congrArg (Expr.smartMul e1201) derivative_90_7)).trans (by with_unfolding_all rfl)

theorem derivative_1210_7 : e1210.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_7 derivative_1209_7).trans (by with_unfolding_all rfl)

theorem derivative_1211_7 : e1211.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1210_7) (congrArg (Expr.smartMul e1210) derivative_91_7)).trans (by with_unfolding_all rfl)

theorem derivative_1212_7 : e1212.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1211_7 derivative_1211_7).trans (by with_unfolding_all rfl)

theorem derivative_1213_7 : e1213.diff ⟨7, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1212_7).trans (by with_unfolding_all rfl)

theorem derivative_1214_7 : e1214.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e222) derivative_1213_7) (congrArg (Expr.smartMul e1213) derivative_222_7)).trans (by with_unfolding_all rfl)

theorem derivative_1215_7 : e1215.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e220) derivative_1214_7) (congrArg (Expr.smartMul e1214) derivative_220_7)).trans (by with_unfolding_all rfl)

theorem derivative_1216_7 : e1216.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1215_7) (congrArg (Expr.smartMul e1215) derivative_126_7)).trans (by with_unfolding_all rfl)

theorem derivative_1217_7 : e1217.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1210_7) (congrArg (Expr.smartMul e1210) derivative_67_7)).trans (by with_unfolding_all rfl)

theorem derivative_1218_7 : e1218.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1217_7) (congrArg (Expr.smartMul e1217) derivative_127_7)).trans (by with_unfolding_all rfl)

theorem derivative_1219_7 : e1219.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1216_7 derivative_1218_7).trans (by with_unfolding_all rfl)

theorem derivative_1220_7 : e1220.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1203_7 derivative_1219_7).trans (by with_unfolding_all rfl)

theorem derivative_1221_7 : e1221.diff ⟨7, by decide⟩ = e14269 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1220_7) (congrArg (Expr.smartMul e1220) derivative_125_7)).trans (by with_unfolding_all rfl)

theorem derivative_1222_7 : e1222.diff ⟨7, by decide⟩ = e14270 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1214_7) (congrArg (Expr.smartMul e1214) derivative_101_7)).trans (by with_unfolding_all rfl)

theorem derivative_1223_7 : e1223.diff ⟨7, by decide⟩ = e14271 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1210_7) (congrArg (Expr.smartMul e1210) derivative_86_7)).trans (by with_unfolding_all rfl)

theorem derivative_1224_7 : e1224.diff ⟨7, by decide⟩ = e14272 := (congrArg Expr.smartNeg derivative_1223_7).trans (by with_unfolding_all rfl)

theorem derivative_1225_7 : e1225.diff ⟨7, by decide⟩ = e14273 := (congrArg₂ Expr.smartAdd derivative_1222_7 derivative_1224_7).trans (by with_unfolding_all rfl)

theorem derivative_1226_7 : e1226.diff ⟨7, by decide⟩ = e14276 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1225_7) (congrArg (Expr.smartMul e1225) derivative_111_7)).trans (by with_unfolding_all rfl)

theorem derivative_1227_7 : e1227.diff ⟨7, by decide⟩ = e14277 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1210_7) (congrArg (Expr.smartMul e1210) derivative_101_7)).trans (by with_unfolding_all rfl)

theorem derivative_1228_7 : e1228.diff ⟨7, by decide⟩ = e14278 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1214_7) (congrArg (Expr.smartMul e1214) derivative_86_7)).trans (by with_unfolding_all rfl)

theorem derivative_1229_7 : e1229.diff ⟨7, by decide⟩ = e14279 := (congrArg₂ Expr.smartAdd derivative_1227_7 derivative_1228_7).trans (by with_unfolding_all rfl)

theorem derivative_1230_7 : e1230.diff ⟨7, by decide⟩ = e14282 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1229_7) (congrArg (Expr.smartMul e1229) derivative_104_7)).trans (by with_unfolding_all rfl)

theorem derivative_1231_7 : e1231.diff ⟨7, by decide⟩ = e14283 := (congrArg₂ Expr.smartAdd derivative_1230_7 derivative_1230_7).trans (by with_unfolding_all rfl)

theorem derivative_1232_7 : e1232.diff ⟨7, by decide⟩ = e14284 := (congrArg Expr.smartNeg derivative_1231_7).trans (by with_unfolding_all rfl)

theorem derivative_1233_7 : e1233.diff ⟨7, by decide⟩ = e14287 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e237) derivative_1232_7) (congrArg (Expr.smartMul e1232) derivative_237_7)).trans (by with_unfolding_all rfl)

theorem derivative_1234_7 : e1234.diff ⟨7, by decide⟩ = e14290 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1233_7) (congrArg (Expr.smartMul e1233) derivative_101_7)).trans (by with_unfolding_all rfl)

theorem derivative_1235_7 : e1235.diff ⟨7, by decide⟩ = e14293 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1229_7) (congrArg (Expr.smartMul e1229) derivative_86_7)).trans (by with_unfolding_all rfl)

theorem derivative_1236_7 : e1236.diff ⟨7, by decide⟩ = e14294 := (congrArg₂ Expr.smartAdd derivative_1234_7 derivative_1235_7).trans (by with_unfolding_all rfl)

theorem derivative_1237_7 : e1237.diff ⟨7, by decide⟩ = e14297 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1236_7) (congrArg (Expr.smartMul e1236) derivative_115_7)).trans (by with_unfolding_all rfl)

theorem derivative_1238_7 : e1238.diff ⟨7, by decide⟩ = e14298 := (congrArg₂ Expr.smartAdd derivative_1226_7 derivative_1237_7).trans (by with_unfolding_all rfl)

theorem derivative_1239_7 : e1239.diff ⟨7, by decide⟩ = e14301 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e230) derivative_1238_7) (congrArg (Expr.smartMul e1238) derivative_230_7)).trans (by with_unfolding_all rfl)

theorem derivative_1240_7 : e1240.diff ⟨7, by decide⟩ = e14304 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1239_7) (congrArg (Expr.smartMul e1239) derivative_122_7)).trans (by with_unfolding_all rfl)

theorem derivative_1241_7 : e1241.diff ⟨7, by decide⟩ = e14305 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1233_7) (congrArg (Expr.smartMul e1233) derivative_97_7)).trans (by with_unfolding_all rfl)

theorem derivative_1242_7 : e1242.diff ⟨7, by decide⟩ = e14306 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1214_7) (congrArg (Expr.smartMul e1214) derivative_108_7)).trans (by with_unfolding_all rfl)

theorem derivative_1243_7 : e1243.diff ⟨7, by decide⟩ = e14307 := (congrArg₂ Expr.smartAdd derivative_1241_7 derivative_1242_7).trans (by with_unfolding_all rfl)

theorem derivative_1244_7 : e1244.diff ⟨7, by decide⟩ = e14310 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1243_7) (congrArg (Expr.smartMul e1243) derivative_124_7)).trans (by with_unfolding_all rfl)

theorem derivative_1245_7 : e1245.diff ⟨7, by decide⟩ = e14311 := (congrArg₂ Expr.smartAdd derivative_1240_7 derivative_1244_7).trans (by with_unfolding_all rfl)

theorem derivative_1246_7 : e1246.diff ⟨7, by decide⟩ = e14312 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1245_7) (congrArg (Expr.smartMul e1245) derivative_129_7)).trans (by with_unfolding_all rfl)

theorem derivative_1247_7 : e1247.diff ⟨7, by decide⟩ = e14313 := (congrArg₂ Expr.smartAdd derivative_1221_7 derivative_1246_7).trans (by with_unfolding_all rfl)

theorem derivative_1248_7 : e1248.diff ⟨7, by decide⟩ = e14316 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e240) derivative_1236_7) (congrArg (Expr.smartMul e1236) derivative_240_7)).trans (by with_unfolding_all rfl)

theorem derivative_1249_7 : e1249.diff ⟨7, by decide⟩ = e14319 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1248_7) (congrArg (Expr.smartMul e1248) derivative_119_7)).trans (by with_unfolding_all rfl)

theorem derivative_1250_7 : e1250.diff ⟨7, by decide⟩ = e14322 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1229_7) (congrArg (Expr.smartMul e1229) derivative_101_7)).trans (by with_unfolding_all rfl)

theorem derivative_1251_7 : e1251.diff ⟨7, by decide⟩ = e14325 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1233_7) (congrArg (Expr.smartMul e1233) derivative_86_7)).trans (by with_unfolding_all rfl)

theorem derivative_1252_7 : e1252.diff ⟨7, by decide⟩ = e14326 := (congrArg Expr.smartNeg derivative_1251_7).trans (by with_unfolding_all rfl)

theorem derivative_1253_7 : e1253.diff ⟨7, by decide⟩ = e14327 := (congrArg₂ Expr.smartAdd derivative_1250_7 derivative_1252_7).trans (by with_unfolding_all rfl)

theorem derivative_1254_7 : e1254.diff ⟨7, by decide⟩ = e14330 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1253_7) (congrArg (Expr.smartMul e1253) derivative_120_7)).trans (by with_unfolding_all rfl)

theorem derivative_1255_7 : e1255.diff ⟨7, by decide⟩ = e14331 := (congrArg₂ Expr.smartAdd derivative_1249_7 derivative_1254_7).trans (by with_unfolding_all rfl)

theorem derivative_1256_7 : e1256.diff ⟨7, by decide⟩ = e14332 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1255_7) (congrArg (Expr.smartMul e1255) derivative_73_7)).trans (by with_unfolding_all rfl)

theorem derivative_1257_7 : e1257.diff ⟨7, by decide⟩ = e14333 := (congrArg₂ Expr.smartAdd derivative_1247_7 derivative_1256_7).trans (by with_unfolding_all rfl)

theorem derivative_1258_7 : e1258.diff ⟨7, by decide⟩ = e14336 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1255_7) (congrArg (Expr.smartMul e1255) derivative_121_7)).trans (by with_unfolding_all rfl)

theorem derivative_1259_7 : e1259.diff ⟨7, by decide⟩ = e14337 := (congrArg₂ Expr.smartAdd derivative_1258_7 derivative_1258_7).trans (by with_unfolding_all rfl)

theorem derivative_1260_7 : e1260.diff ⟨7, by decide⟩ = e14340 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e250) derivative_1259_7) (congrArg (Expr.smartMul e1259) derivative_250_7)).trans (by with_unfolding_all rfl)

theorem derivative_1261_7 : e1261.diff ⟨7, by decide⟩ = e14343 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1260_7) (congrArg (Expr.smartMul e1260) derivative_248_7)).trans (by with_unfolding_all rfl)

theorem derivative_1262_7 : e1262.diff ⟨7, by decide⟩ = e14346 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1261_7) (congrArg (Expr.smartMul e1261) derivative_121_7)).trans (by with_unfolding_all rfl)

theorem derivative_1263_7 : e1263.diff ⟨7, by decide⟩ = e14349 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1255_7) (congrArg (Expr.smartMul e1255) derivative_147_7)).trans (by with_unfolding_all rfl)

theorem derivative_1264_7 : e1264.diff ⟨7, by decide⟩ = e14350 := (congrArg₂ Expr.smartAdd derivative_1262_7 derivative_1263_7).trans (by with_unfolding_all rfl)

theorem derivative_1265_7 : e1265.diff ⟨7, by decide⟩ = e14353 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1264_7) (congrArg (Expr.smartMul e1264) derivative_148_7)).trans (by with_unfolding_all rfl)

theorem derivative_1266_7 : e1266.diff ⟨7, by decide⟩ = e14354 := (congrArg₂ Expr.smartAdd derivative_1265_7 derivative_1265_7).trans (by with_unfolding_all rfl)

theorem derivative_1267_7 : e1267.diff ⟨7, by decide⟩ = e14355 := (congrArg Expr.smartNeg derivative_1266_7).trans (by with_unfolding_all rfl)

theorem derivative_1268_7 : e1268.diff ⟨7, by decide⟩ = e14358 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1267_7) (congrArg (Expr.smartMul e1267) derivative_245_7)).trans (by with_unfolding_all rfl)

theorem derivative_1269_7 : e1269.diff ⟨7, by decide⟩ = e14361 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1268_7) (congrArg (Expr.smartMul e1268) derivative_243_7)).trans (by with_unfolding_all rfl)

theorem derivative_1270_7 : e1270.diff ⟨7, by decide⟩ = e14364 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1269_7) (congrArg (Expr.smartMul e1269) derivative_183_7)).trans (by with_unfolding_all rfl)

theorem derivative_1271_7 : e1271.diff ⟨7, by decide⟩ = e14365 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1264_7) (congrArg (Expr.smartMul e1264) derivative_67_7)).trans (by with_unfolding_all rfl)

theorem derivative_1272_7 : e1272.diff ⟨7, by decide⟩ = e14368 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1271_7) (congrArg (Expr.smartMul e1271) derivative_184_7)).trans (by with_unfolding_all rfl)

theorem derivative_1273_7 : e1273.diff ⟨7, by decide⟩ = e14369 := (congrArg₂ Expr.smartAdd derivative_1270_7 derivative_1272_7).trans (by with_unfolding_all rfl)

theorem derivative_1274_7 : e1274.diff ⟨7, by decide⟩ = e14370 := (congrArg₂ Expr.smartAdd derivative_1257_7 derivative_1273_7).trans (by with_unfolding_all rfl)

theorem derivative_1275_7 : e1275.diff ⟨7, by decide⟩ = e14373 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1274_7) (congrArg (Expr.smartMul e1274) derivative_182_7)).trans (by with_unfolding_all rfl)

theorem derivative_1276_7 : e1276.diff ⟨7, by decide⟩ = e14374 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1268_7) (congrArg (Expr.smartMul e1268) derivative_158_7)).trans (by with_unfolding_all rfl)

theorem derivative_1277_7 : e1277.diff ⟨7, by decide⟩ = e14375 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1264_7) (congrArg (Expr.smartMul e1264) derivative_143_7)).trans (by with_unfolding_all rfl)

theorem derivative_1278_7 : e1278.diff ⟨7, by decide⟩ = e14376 := (congrArg Expr.smartNeg derivative_1277_7).trans (by with_unfolding_all rfl)

theorem derivative_1279_7 : e1279.diff ⟨7, by decide⟩ = e14377 := (congrArg₂ Expr.smartAdd derivative_1276_7 derivative_1278_7).trans (by with_unfolding_all rfl)

theorem derivative_1280_7 : e1280.diff ⟨7, by decide⟩ = e14380 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1279_7) (congrArg (Expr.smartMul e1279) derivative_168_7)).trans (by with_unfolding_all rfl)

theorem derivative_1281_7 : e1281.diff ⟨7, by decide⟩ = e14381 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1264_7) (congrArg (Expr.smartMul e1264) derivative_158_7)).trans (by with_unfolding_all rfl)

theorem derivative_1282_7 : e1282.diff ⟨7, by decide⟩ = e14382 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1268_7) (congrArg (Expr.smartMul e1268) derivative_143_7)).trans (by with_unfolding_all rfl)

theorem derivative_1283_7 : e1283.diff ⟨7, by decide⟩ = e14383 := (congrArg₂ Expr.smartAdd derivative_1281_7 derivative_1282_7).trans (by with_unfolding_all rfl)

theorem derivative_1284_7 : e1284.diff ⟨7, by decide⟩ = e14386 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1283_7) (congrArg (Expr.smartMul e1283) derivative_161_7)).trans (by with_unfolding_all rfl)

theorem derivative_1285_7 : e1285.diff ⟨7, by decide⟩ = e14387 := (congrArg₂ Expr.smartAdd derivative_1284_7 derivative_1284_7).trans (by with_unfolding_all rfl)

theorem derivative_1286_7 : e1286.diff ⟨7, by decide⟩ = e14388 := (congrArg Expr.smartNeg derivative_1285_7).trans (by with_unfolding_all rfl)

theorem derivative_1287_7 : e1287.diff ⟨7, by decide⟩ = e14391 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1286_7) (congrArg (Expr.smartMul e1286) derivative_260_7)).trans (by with_unfolding_all rfl)

theorem derivative_1288_7 : e1288.diff ⟨7, by decide⟩ = e14392 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1287_7) (congrArg (Expr.smartMul e1287) derivative_158_7)).trans (by with_unfolding_all rfl)

theorem derivative_1289_7 : e1289.diff ⟨7, by decide⟩ = e14393 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1283_7) (congrArg (Expr.smartMul e1283) derivative_143_7)).trans (by with_unfolding_all rfl)

theorem derivative_1290_7 : e1290.diff ⟨7, by decide⟩ = e14394 := (congrArg₂ Expr.smartAdd derivative_1288_7 derivative_1289_7).trans (by with_unfolding_all rfl)

theorem derivative_1291_7 : e1291.diff ⟨7, by decide⟩ = e14397 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1290_7) (congrArg (Expr.smartMul e1290) derivative_172_7)).trans (by with_unfolding_all rfl)

theorem derivative_1292_7 : e1292.diff ⟨7, by decide⟩ = e14398 := (congrArg₂ Expr.smartAdd derivative_1280_7 derivative_1291_7).trans (by with_unfolding_all rfl)

theorem derivative_1293_7 : e1293.diff ⟨7, by decide⟩ = e14401 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1292_7) (congrArg (Expr.smartMul e1292) derivative_253_7)).trans (by with_unfolding_all rfl)

theorem derivative_1294_7 : e1294.diff ⟨7, by decide⟩ = e14404 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1293_7) (congrArg (Expr.smartMul e1293) derivative_179_7)).trans (by with_unfolding_all rfl)

theorem derivative_1295_7 : e1295.diff ⟨7, by decide⟩ = e14407 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1287_7) (congrArg (Expr.smartMul e1287) derivative_154_7)).trans (by with_unfolding_all rfl)

theorem derivative_1296_7 : e1296.diff ⟨7, by decide⟩ = e14410 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1268_7) (congrArg (Expr.smartMul e1268) derivative_165_7)).trans (by with_unfolding_all rfl)

theorem derivative_1297_7 : e1297.diff ⟨7, by decide⟩ = e14411 := (congrArg₂ Expr.smartAdd derivative_1295_7 derivative_1296_7).trans (by with_unfolding_all rfl)

theorem derivative_1298_7 : e1298.diff ⟨7, by decide⟩ = e14414 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1297_7) (congrArg (Expr.smartMul e1297) derivative_181_7)).trans (by with_unfolding_all rfl)

theorem derivative_1299_7 : e1299.diff ⟨7, by decide⟩ = e14415 := (congrArg₂ Expr.smartAdd derivative_1294_7 derivative_1298_7).trans (by with_unfolding_all rfl)

theorem derivative_1300_7 : e1300.diff ⟨7, by decide⟩ = e14418 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1299_7) (congrArg (Expr.smartMul e1299) derivative_186_7)).trans (by with_unfolding_all rfl)

theorem derivative_1301_7 : e1301.diff ⟨7, by decide⟩ = e14419 := (congrArg₂ Expr.smartAdd derivative_1275_7 derivative_1300_7).trans (by with_unfolding_all rfl)

theorem derivative_1302_7 : e1302.diff ⟨7, by decide⟩ = e14422 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1290_7) (congrArg (Expr.smartMul e1290) derivative_263_7)).trans (by with_unfolding_all rfl)

theorem derivative_1303_7 : e1303.diff ⟨7, by decide⟩ = e14425 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1302_7) (congrArg (Expr.smartMul e1302) derivative_176_7)).trans (by with_unfolding_all rfl)

theorem derivative_1304_7 : e1304.diff ⟨7, by decide⟩ = e14426 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1283_7) (congrArg (Expr.smartMul e1283) derivative_158_7)).trans (by with_unfolding_all rfl)

theorem derivative_1305_7 : e1305.diff ⟨7, by decide⟩ = e14427 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1287_7) (congrArg (Expr.smartMul e1287) derivative_143_7)).trans (by with_unfolding_all rfl)

theorem derivative_1306_7 : e1306.diff ⟨7, by decide⟩ = e14428 := (congrArg Expr.smartNeg derivative_1305_7).trans (by with_unfolding_all rfl)

theorem derivative_1307_7 : e1307.diff ⟨7, by decide⟩ = e14429 := (congrArg₂ Expr.smartAdd derivative_1304_7 derivative_1306_7).trans (by with_unfolding_all rfl)

theorem derivative_1308_7 : e1308.diff ⟨7, by decide⟩ = e14432 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1307_7) (congrArg (Expr.smartMul e1307) derivative_177_7)).trans (by with_unfolding_all rfl)

theorem derivative_1309_7 : e1309.diff ⟨7, by decide⟩ = e14433 := (congrArg₂ Expr.smartAdd derivative_1303_7 derivative_1308_7).trans (by with_unfolding_all rfl)

theorem derivative_1310_7 : e1310.diff ⟨7, by decide⟩ = e14434 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1309_7) (congrArg (Expr.smartMul e1309) derivative_188_7)).trans (by with_unfolding_all rfl)

theorem derivative_1311_7 : e1311.diff ⟨7, by decide⟩ = e14435 := (congrArg₂ Expr.smartAdd derivative_1301_7 derivative_1310_7).trans (by with_unfolding_all rfl)

theorem derivative_194_8 : e194.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_8).trans (by with_unfolding_all rfl)

theorem derivative_1143_8 : e1143.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_8) (congrArg (Expr.smartMul e2) derivative_194_8)).trans (by with_unfolding_all rfl)

theorem derivative_191_8 : e191.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_8) (congrArg (Expr.smartMul e6) derivative_6_8)).trans (by with_unfolding_all rfl)

theorem derivative_192_8 : e192.diff ⟨8, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_8).trans (by with_unfolding_all rfl)

theorem derivative_193_8 : e193.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_8).trans (by with_unfolding_all rfl)

theorem derivative_1144_8 : e1144.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1143_8) (congrArg (Expr.smartMul e1143) derivative_193_8)).trans (by with_unfolding_all rfl)

theorem derivative_1145_8 : e1145.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1144_8) (congrArg (Expr.smartMul e1144) derivative_5_8)).trans (by with_unfolding_all rfl)

theorem derivative_1146_8 : e1146.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_8) (congrArg (Expr.smartMul e2) derivative_6_8)).trans (by with_unfolding_all rfl)

theorem derivative_1147_8 : e1147.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1146_8) (congrArg (Expr.smartMul e1146) derivative_7_8)).trans (by with_unfolding_all rfl)

theorem derivative_1148_8 : e1148.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1145_8 derivative_1147_8).trans (by with_unfolding_all rfl)

theorem derivative_1149_8 : e1149.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1148_8) (congrArg (Expr.smartMul e1148) derivative_10_8)).trans (by with_unfolding_all rfl)

theorem derivative_1150_8 : e1150.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1148_8) (congrArg (Expr.smartMul e1148) derivative_8_8)).trans (by with_unfolding_all rfl)

theorem derivative_1151_8 : e1151.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1150_8 derivative_1150_8).trans (by with_unfolding_all rfl)

theorem derivative_203_8 : e203.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_8) (congrArg (Expr.smartMul e30) derivative_13_8)).trans (by with_unfolding_all rfl)

theorem derivative_204_8 : e204.diff ⟨8, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_8).trans (by with_unfolding_all rfl)

theorem derivative_1152_8 : e1152.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1151_8) (congrArg (Expr.smartMul e1151) derivative_204_8)).trans (by with_unfolding_all rfl)

theorem derivative_200_8 : e200.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_8) (congrArg (Expr.smartMul e30) derivative_30_8)).trans (by with_unfolding_all rfl)

theorem derivative_201_8 : e201.diff ⟨8, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_8).trans (by with_unfolding_all rfl)

theorem derivative_202_8 : e202.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_8).trans (by with_unfolding_all rfl)

theorem derivative_1153_8 : e1153.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1152_8) (congrArg (Expr.smartMul e1152) derivative_202_8)).trans (by with_unfolding_all rfl)

theorem derivative_1154_8 : e1154.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1153_8) (congrArg (Expr.smartMul e1153) derivative_8_8)).trans (by with_unfolding_all rfl)

theorem derivative_1155_8 : e1155.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1148_8) (congrArg (Expr.smartMul e1148) derivative_31_8)).trans (by with_unfolding_all rfl)

theorem derivative_1156_8 : e1156.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_8 derivative_1155_8).trans (by with_unfolding_all rfl)

theorem derivative_1157_8 : e1157.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1156_8) (congrArg (Expr.smartMul e1156) derivative_32_8)).trans (by with_unfolding_all rfl)

theorem derivative_1158_8 : e1158.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1157_8 derivative_1157_8).trans (by with_unfolding_all rfl)

theorem derivative_1159_8 : e1159.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1158_8).trans (by with_unfolding_all rfl)

theorem derivative_1160_8 : e1160.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1159_8) (congrArg (Expr.smartMul e1159) derivative_199_8)).trans (by with_unfolding_all rfl)

theorem derivative_1161_8 : e1161.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1160_8) (congrArg (Expr.smartMul e1160) derivative_197_8)).trans (by with_unfolding_all rfl)

theorem derivative_1162_8 : e1162.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1161_8) (congrArg (Expr.smartMul e1161) derivative_68_8)).trans (by with_unfolding_all rfl)

theorem derivative_1163_8 : e1163.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1156_8) (congrArg (Expr.smartMul e1156) derivative_67_8)).trans (by with_unfolding_all rfl)

theorem derivative_1164_8 : e1164.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1163_8) (congrArg (Expr.smartMul e1163) derivative_69_8)).trans (by with_unfolding_all rfl)

theorem derivative_1165_8 : e1165.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1162_8 derivative_1164_8).trans (by with_unfolding_all rfl)

theorem derivative_1166_8 : e1166.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1149_8 derivative_1165_8).trans (by with_unfolding_all rfl)

theorem derivative_1167_8 : e1167.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1166_8) (congrArg (Expr.smartMul e1166) derivative_66_8)).trans (by with_unfolding_all rfl)

theorem derivative_1168_8 : e1168.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1160_8) (congrArg (Expr.smartMul e1160) derivative_42_8)).trans (by with_unfolding_all rfl)

theorem derivative_1169_8 : e1169.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1156_8) (congrArg (Expr.smartMul e1156) derivative_26_8)).trans (by with_unfolding_all rfl)

theorem derivative_1170_8 : e1170.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1169_8).trans (by with_unfolding_all rfl)

theorem derivative_1171_8 : e1171.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1168_8 derivative_1170_8).trans (by with_unfolding_all rfl)

theorem derivative_1172_8 : e1172.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1171_8) (congrArg (Expr.smartMul e1171) derivative_52_8)).trans (by with_unfolding_all rfl)

theorem derivative_1173_8 : e1173.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1156_8) (congrArg (Expr.smartMul e1156) derivative_42_8)).trans (by with_unfolding_all rfl)

theorem derivative_1174_8 : e1174.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1160_8) (congrArg (Expr.smartMul e1160) derivative_26_8)).trans (by with_unfolding_all rfl)

theorem derivative_1175_8 : e1175.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_8 derivative_1174_8).trans (by with_unfolding_all rfl)

theorem derivative_1176_8 : e1176.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1175_8) (congrArg (Expr.smartMul e1175) derivative_45_8)).trans (by with_unfolding_all rfl)

theorem derivative_1177_8 : e1177.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1176_8 derivative_1176_8).trans (by with_unfolding_all rfl)

theorem derivative_1178_8 : e1178.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1177_8).trans (by with_unfolding_all rfl)

theorem derivative_1179_8 : e1179.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e214) derivative_1178_8) (congrArg (Expr.smartMul e1178) derivative_214_8)).trans (by with_unfolding_all rfl)

theorem derivative_1180_8 : e1180.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1179_8) (congrArg (Expr.smartMul e1179) derivative_42_8)).trans (by with_unfolding_all rfl)

theorem derivative_1181_8 : e1181.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1175_8) (congrArg (Expr.smartMul e1175) derivative_26_8)).trans (by with_unfolding_all rfl)

theorem derivative_1182_8 : e1182.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1180_8 derivative_1181_8).trans (by with_unfolding_all rfl)

theorem derivative_1183_8 : e1183.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1182_8) (congrArg (Expr.smartMul e1182) derivative_56_8)).trans (by with_unfolding_all rfl)

theorem derivative_1184_8 : e1184.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1172_8 derivative_1183_8).trans (by with_unfolding_all rfl)

theorem derivative_1185_8 : e1185.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1184_8) (congrArg (Expr.smartMul e1184) derivative_207_8)).trans (by with_unfolding_all rfl)

theorem derivative_1186_8 : e1186.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1185_8) (congrArg (Expr.smartMul e1185) derivative_63_8)).trans (by with_unfolding_all rfl)

theorem derivative_1187_8 : e1187.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1179_8) (congrArg (Expr.smartMul e1179) derivative_38_8)).trans (by with_unfolding_all rfl)

theorem derivative_1188_8 : e1188.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1160_8) (congrArg (Expr.smartMul e1160) derivative_49_8)).trans (by with_unfolding_all rfl)

theorem derivative_1189_8 : e1189.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1187_8 derivative_1188_8).trans (by with_unfolding_all rfl)

theorem derivative_1190_8 : e1190.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1189_8) (congrArg (Expr.smartMul e1189) derivative_65_8)).trans (by with_unfolding_all rfl)

theorem derivative_1191_8 : e1191.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1186_8 derivative_1190_8).trans (by with_unfolding_all rfl)

theorem derivative_1192_8 : e1192.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1191_8) (congrArg (Expr.smartMul e1191) derivative_71_8)).trans (by with_unfolding_all rfl)

theorem derivative_1193_8 : e1193.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1167_8 derivative_1192_8).trans (by with_unfolding_all rfl)

theorem derivative_1194_8 : e1194.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e217) derivative_1182_8) (congrArg (Expr.smartMul e1182) derivative_217_8)).trans (by with_unfolding_all rfl)

theorem derivative_1195_8 : e1195.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1194_8) (congrArg (Expr.smartMul e1194) derivative_60_8)).trans (by with_unfolding_all rfl)

theorem derivative_1196_8 : e1196.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1175_8) (congrArg (Expr.smartMul e1175) derivative_42_8)).trans (by with_unfolding_all rfl)

theorem derivative_1197_8 : e1197.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1179_8) (congrArg (Expr.smartMul e1179) derivative_26_8)).trans (by with_unfolding_all rfl)

theorem derivative_1198_8 : e1198.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1197_8).trans (by with_unfolding_all rfl)

theorem derivative_1199_8 : e1199.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1196_8 derivative_1198_8).trans (by with_unfolding_all rfl)

theorem derivative_1200_8 : e1200.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1199_8) (congrArg (Expr.smartMul e1199) derivative_61_8)).trans (by with_unfolding_all rfl)

theorem derivative_1201_8 : e1201.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1195_8 derivative_1200_8).trans (by with_unfolding_all rfl)

theorem derivative_1202_8 : e1202.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1201_8) (congrArg (Expr.smartMul e1201) derivative_73_8)).trans (by with_unfolding_all rfl)

theorem derivative_1203_8 : e1203.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_8 derivative_1202_8).trans (by with_unfolding_all rfl)

theorem derivative_1204_8 : e1204.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1201_8) (congrArg (Expr.smartMul e1201) derivative_62_8)).trans (by with_unfolding_all rfl)

theorem derivative_1205_8 : e1205.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1204_8 derivative_1204_8).trans (by with_unfolding_all rfl)

theorem derivative_1206_8 : e1206.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1205_8) (congrArg (Expr.smartMul e1205) derivative_227_8)).trans (by with_unfolding_all rfl)

theorem derivative_1207_8 : e1207.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e225) derivative_1206_8) (congrArg (Expr.smartMul e1206) derivative_225_8)).trans (by with_unfolding_all rfl)

theorem derivative_1208_8 : e1208.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1207_8) (congrArg (Expr.smartMul e1207) derivative_62_8)).trans (by with_unfolding_all rfl)

theorem derivative_1209_8 : e1209.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1201_8) (congrArg (Expr.smartMul e1201) derivative_90_8)).trans (by with_unfolding_all rfl)

theorem derivative_1210_8 : e1210.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_8 derivative_1209_8).trans (by with_unfolding_all rfl)

theorem derivative_1211_8 : e1211.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1210_8) (congrArg (Expr.smartMul e1210) derivative_91_8)).trans (by with_unfolding_all rfl)

theorem derivative_1212_8 : e1212.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1211_8 derivative_1211_8).trans (by with_unfolding_all rfl)

theorem derivative_1213_8 : e1213.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1212_8).trans (by with_unfolding_all rfl)

theorem derivative_1214_8 : e1214.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e222) derivative_1213_8) (congrArg (Expr.smartMul e1213) derivative_222_8)).trans (by with_unfolding_all rfl)

theorem derivative_1215_8 : e1215.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e220) derivative_1214_8) (congrArg (Expr.smartMul e1214) derivative_220_8)).trans (by with_unfolding_all rfl)

theorem derivative_1216_8 : e1216.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1215_8) (congrArg (Expr.smartMul e1215) derivative_126_8)).trans (by with_unfolding_all rfl)

theorem derivative_1217_8 : e1217.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1210_8) (congrArg (Expr.smartMul e1210) derivative_67_8)).trans (by with_unfolding_all rfl)

theorem derivative_1218_8 : e1218.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1217_8) (congrArg (Expr.smartMul e1217) derivative_127_8)).trans (by with_unfolding_all rfl)

theorem derivative_1219_8 : e1219.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1216_8 derivative_1218_8).trans (by with_unfolding_all rfl)

theorem derivative_1220_8 : e1220.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1203_8 derivative_1219_8).trans (by with_unfolding_all rfl)

theorem derivative_1221_8 : e1221.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1220_8) (congrArg (Expr.smartMul e1220) derivative_125_8)).trans (by with_unfolding_all rfl)

theorem derivative_1222_8 : e1222.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1214_8) (congrArg (Expr.smartMul e1214) derivative_101_8)).trans (by with_unfolding_all rfl)

theorem derivative_1223_8 : e1223.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1210_8) (congrArg (Expr.smartMul e1210) derivative_86_8)).trans (by with_unfolding_all rfl)

theorem derivative_1224_8 : e1224.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1223_8).trans (by with_unfolding_all rfl)

theorem derivative_1225_8 : e1225.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1222_8 derivative_1224_8).trans (by with_unfolding_all rfl)

theorem derivative_1226_8 : e1226.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1225_8) (congrArg (Expr.smartMul e1225) derivative_111_8)).trans (by with_unfolding_all rfl)

theorem derivative_1227_8 : e1227.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1210_8) (congrArg (Expr.smartMul e1210) derivative_101_8)).trans (by with_unfolding_all rfl)

theorem derivative_1228_8 : e1228.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1214_8) (congrArg (Expr.smartMul e1214) derivative_86_8)).trans (by with_unfolding_all rfl)

theorem derivative_1229_8 : e1229.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_8 derivative_1228_8).trans (by with_unfolding_all rfl)

theorem derivative_1230_8 : e1230.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1229_8) (congrArg (Expr.smartMul e1229) derivative_104_8)).trans (by with_unfolding_all rfl)

theorem derivative_1231_8 : e1231.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1230_8 derivative_1230_8).trans (by with_unfolding_all rfl)

theorem derivative_1232_8 : e1232.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1231_8).trans (by with_unfolding_all rfl)

theorem derivative_1233_8 : e1233.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e237) derivative_1232_8) (congrArg (Expr.smartMul e1232) derivative_237_8)).trans (by with_unfolding_all rfl)

theorem derivative_1234_8 : e1234.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1233_8) (congrArg (Expr.smartMul e1233) derivative_101_8)).trans (by with_unfolding_all rfl)

theorem derivative_1235_8 : e1235.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1229_8) (congrArg (Expr.smartMul e1229) derivative_86_8)).trans (by with_unfolding_all rfl)

theorem derivative_1236_8 : e1236.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1234_8 derivative_1235_8).trans (by with_unfolding_all rfl)

theorem derivative_1237_8 : e1237.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1236_8) (congrArg (Expr.smartMul e1236) derivative_115_8)).trans (by with_unfolding_all rfl)

theorem derivative_1238_8 : e1238.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1226_8 derivative_1237_8).trans (by with_unfolding_all rfl)

theorem derivative_1239_8 : e1239.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e230) derivative_1238_8) (congrArg (Expr.smartMul e1238) derivative_230_8)).trans (by with_unfolding_all rfl)

theorem derivative_1240_8 : e1240.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1239_8) (congrArg (Expr.smartMul e1239) derivative_122_8)).trans (by with_unfolding_all rfl)

theorem derivative_1241_8 : e1241.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1233_8) (congrArg (Expr.smartMul e1233) derivative_97_8)).trans (by with_unfolding_all rfl)

theorem derivative_1242_8 : e1242.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1214_8) (congrArg (Expr.smartMul e1214) derivative_108_8)).trans (by with_unfolding_all rfl)

theorem derivative_1243_8 : e1243.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1241_8 derivative_1242_8).trans (by with_unfolding_all rfl)

theorem derivative_1244_8 : e1244.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1243_8) (congrArg (Expr.smartMul e1243) derivative_124_8)).trans (by with_unfolding_all rfl)

theorem derivative_1245_8 : e1245.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1240_8 derivative_1244_8).trans (by with_unfolding_all rfl)

theorem derivative_1246_8 : e1246.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1245_8) (congrArg (Expr.smartMul e1245) derivative_129_8)).trans (by with_unfolding_all rfl)

theorem derivative_1247_8 : e1247.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1221_8 derivative_1246_8).trans (by with_unfolding_all rfl)

theorem derivative_1248_8 : e1248.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e240) derivative_1236_8) (congrArg (Expr.smartMul e1236) derivative_240_8)).trans (by with_unfolding_all rfl)

theorem derivative_1249_8 : e1249.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1248_8) (congrArg (Expr.smartMul e1248) derivative_119_8)).trans (by with_unfolding_all rfl)

theorem derivative_1250_8 : e1250.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1229_8) (congrArg (Expr.smartMul e1229) derivative_101_8)).trans (by with_unfolding_all rfl)

theorem derivative_1251_8 : e1251.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1233_8) (congrArg (Expr.smartMul e1233) derivative_86_8)).trans (by with_unfolding_all rfl)

theorem derivative_1252_8 : e1252.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1251_8).trans (by with_unfolding_all rfl)

theorem derivative_1253_8 : e1253.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1250_8 derivative_1252_8).trans (by with_unfolding_all rfl)

theorem derivative_1254_8 : e1254.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1253_8) (congrArg (Expr.smartMul e1253) derivative_120_8)).trans (by with_unfolding_all rfl)

theorem derivative_1255_8 : e1255.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1249_8 derivative_1254_8).trans (by with_unfolding_all rfl)

theorem derivative_1256_8 : e1256.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1255_8) (congrArg (Expr.smartMul e1255) derivative_73_8)).trans (by with_unfolding_all rfl)

theorem derivative_1257_8 : e1257.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_8 derivative_1256_8).trans (by with_unfolding_all rfl)

theorem derivative_1258_8 : e1258.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1255_8) (congrArg (Expr.smartMul e1255) derivative_121_8)).trans (by with_unfolding_all rfl)

theorem derivative_1259_8 : e1259.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1258_8 derivative_1258_8).trans (by with_unfolding_all rfl)

theorem derivative_1260_8 : e1260.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e250) derivative_1259_8) (congrArg (Expr.smartMul e1259) derivative_250_8)).trans (by with_unfolding_all rfl)

theorem derivative_1261_8 : e1261.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1260_8) (congrArg (Expr.smartMul e1260) derivative_248_8)).trans (by with_unfolding_all rfl)

theorem derivative_1262_8 : e1262.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1261_8) (congrArg (Expr.smartMul e1261) derivative_121_8)).trans (by with_unfolding_all rfl)

theorem derivative_1263_8 : e1263.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1255_8) (congrArg (Expr.smartMul e1255) derivative_147_8)).trans (by with_unfolding_all rfl)

theorem derivative_1264_8 : e1264.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_8 derivative_1263_8).trans (by with_unfolding_all rfl)

theorem derivative_1265_8 : e1265.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1264_8) (congrArg (Expr.smartMul e1264) derivative_148_8)).trans (by with_unfolding_all rfl)

theorem derivative_1266_8 : e1266.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1265_8 derivative_1265_8).trans (by with_unfolding_all rfl)

theorem derivative_1267_8 : e1267.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1266_8).trans (by with_unfolding_all rfl)

theorem derivative_1268_8 : e1268.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1267_8) (congrArg (Expr.smartMul e1267) derivative_245_8)).trans (by with_unfolding_all rfl)

theorem derivative_1269_8 : e1269.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1268_8) (congrArg (Expr.smartMul e1268) derivative_243_8)).trans (by with_unfolding_all rfl)

theorem derivative_1270_8 : e1270.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1269_8) (congrArg (Expr.smartMul e1269) derivative_183_8)).trans (by with_unfolding_all rfl)

theorem derivative_1271_8 : e1271.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1264_8) (congrArg (Expr.smartMul e1264) derivative_67_8)).trans (by with_unfolding_all rfl)

theorem derivative_1272_8 : e1272.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1271_8) (congrArg (Expr.smartMul e1271) derivative_184_8)).trans (by with_unfolding_all rfl)

theorem derivative_1273_8 : e1273.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1270_8 derivative_1272_8).trans (by with_unfolding_all rfl)

theorem derivative_1274_8 : e1274.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1257_8 derivative_1273_8).trans (by with_unfolding_all rfl)

theorem derivative_1275_8 : e1275.diff ⟨8, by decide⟩ = e14436 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1274_8) (congrArg (Expr.smartMul e1274) derivative_182_8)).trans (by with_unfolding_all rfl)

theorem derivative_1276_8 : e1276.diff ⟨8, by decide⟩ = e14437 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1268_8) (congrArg (Expr.smartMul e1268) derivative_158_8)).trans (by with_unfolding_all rfl)

theorem derivative_1277_8 : e1277.diff ⟨8, by decide⟩ = e14438 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1264_8) (congrArg (Expr.smartMul e1264) derivative_143_8)).trans (by with_unfolding_all rfl)

theorem derivative_1278_8 : e1278.diff ⟨8, by decide⟩ = e14439 := (congrArg Expr.smartNeg derivative_1277_8).trans (by with_unfolding_all rfl)

theorem derivative_1279_8 : e1279.diff ⟨8, by decide⟩ = e14440 := (congrArg₂ Expr.smartAdd derivative_1276_8 derivative_1278_8).trans (by with_unfolding_all rfl)

theorem derivative_1280_8 : e1280.diff ⟨8, by decide⟩ = e14443 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1279_8) (congrArg (Expr.smartMul e1279) derivative_168_8)).trans (by with_unfolding_all rfl)

theorem derivative_1281_8 : e1281.diff ⟨8, by decide⟩ = e14444 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1264_8) (congrArg (Expr.smartMul e1264) derivative_158_8)).trans (by with_unfolding_all rfl)

theorem derivative_1282_8 : e1282.diff ⟨8, by decide⟩ = e14445 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1268_8) (congrArg (Expr.smartMul e1268) derivative_143_8)).trans (by with_unfolding_all rfl)

theorem derivative_1283_8 : e1283.diff ⟨8, by decide⟩ = e14446 := (congrArg₂ Expr.smartAdd derivative_1281_8 derivative_1282_8).trans (by with_unfolding_all rfl)

theorem derivative_1284_8 : e1284.diff ⟨8, by decide⟩ = e14449 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1283_8) (congrArg (Expr.smartMul e1283) derivative_161_8)).trans (by with_unfolding_all rfl)

theorem derivative_1285_8 : e1285.diff ⟨8, by decide⟩ = e14450 := (congrArg₂ Expr.smartAdd derivative_1284_8 derivative_1284_8).trans (by with_unfolding_all rfl)

theorem derivative_1286_8 : e1286.diff ⟨8, by decide⟩ = e14451 := (congrArg Expr.smartNeg derivative_1285_8).trans (by with_unfolding_all rfl)

theorem derivative_1287_8 : e1287.diff ⟨8, by decide⟩ = e14454 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1286_8) (congrArg (Expr.smartMul e1286) derivative_260_8)).trans (by with_unfolding_all rfl)

theorem derivative_1288_8 : e1288.diff ⟨8, by decide⟩ = e14457 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1287_8) (congrArg (Expr.smartMul e1287) derivative_158_8)).trans (by with_unfolding_all rfl)

theorem derivative_1289_8 : e1289.diff ⟨8, by decide⟩ = e14460 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1283_8) (congrArg (Expr.smartMul e1283) derivative_143_8)).trans (by with_unfolding_all rfl)

theorem derivative_1290_8 : e1290.diff ⟨8, by decide⟩ = e14461 := (congrArg₂ Expr.smartAdd derivative_1288_8 derivative_1289_8).trans (by with_unfolding_all rfl)

theorem derivative_1291_8 : e1291.diff ⟨8, by decide⟩ = e14464 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1290_8) (congrArg (Expr.smartMul e1290) derivative_172_8)).trans (by with_unfolding_all rfl)

theorem derivative_1292_8 : e1292.diff ⟨8, by decide⟩ = e14465 := (congrArg₂ Expr.smartAdd derivative_1280_8 derivative_1291_8).trans (by with_unfolding_all rfl)

theorem derivative_1293_8 : e1293.diff ⟨8, by decide⟩ = e14468 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1292_8) (congrArg (Expr.smartMul e1292) derivative_253_8)).trans (by with_unfolding_all rfl)

theorem derivative_1294_8 : e1294.diff ⟨8, by decide⟩ = e14471 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1293_8) (congrArg (Expr.smartMul e1293) derivative_179_8)).trans (by with_unfolding_all rfl)

theorem derivative_1295_8 : e1295.diff ⟨8, by decide⟩ = e14472 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1287_8) (congrArg (Expr.smartMul e1287) derivative_154_8)).trans (by with_unfolding_all rfl)

theorem derivative_1296_8 : e1296.diff ⟨8, by decide⟩ = e14473 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1268_8) (congrArg (Expr.smartMul e1268) derivative_165_8)).trans (by with_unfolding_all rfl)

theorem derivative_1297_8 : e1297.diff ⟨8, by decide⟩ = e14474 := (congrArg₂ Expr.smartAdd derivative_1295_8 derivative_1296_8).trans (by with_unfolding_all rfl)

theorem derivative_1298_8 : e1298.diff ⟨8, by decide⟩ = e14477 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1297_8) (congrArg (Expr.smartMul e1297) derivative_181_8)).trans (by with_unfolding_all rfl)

theorem derivative_1299_8 : e1299.diff ⟨8, by decide⟩ = e14478 := (congrArg₂ Expr.smartAdd derivative_1294_8 derivative_1298_8).trans (by with_unfolding_all rfl)

theorem derivative_1300_8 : e1300.diff ⟨8, by decide⟩ = e14479 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1299_8) (congrArg (Expr.smartMul e1299) derivative_186_8)).trans (by with_unfolding_all rfl)

theorem derivative_1301_8 : e1301.diff ⟨8, by decide⟩ = e14480 := (congrArg₂ Expr.smartAdd derivative_1275_8 derivative_1300_8).trans (by with_unfolding_all rfl)

theorem derivative_1302_8 : e1302.diff ⟨8, by decide⟩ = e14483 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1290_8) (congrArg (Expr.smartMul e1290) derivative_263_8)).trans (by with_unfolding_all rfl)

theorem derivative_1303_8 : e1303.diff ⟨8, by decide⟩ = e14486 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1302_8) (congrArg (Expr.smartMul e1302) derivative_176_8)).trans (by with_unfolding_all rfl)

theorem derivative_1304_8 : e1304.diff ⟨8, by decide⟩ = e14489 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1283_8) (congrArg (Expr.smartMul e1283) derivative_158_8)).trans (by with_unfolding_all rfl)

theorem derivative_1305_8 : e1305.diff ⟨8, by decide⟩ = e14492 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1287_8) (congrArg (Expr.smartMul e1287) derivative_143_8)).trans (by with_unfolding_all rfl)

theorem derivative_1306_8 : e1306.diff ⟨8, by decide⟩ = e14493 := (congrArg Expr.smartNeg derivative_1305_8).trans (by with_unfolding_all rfl)

theorem derivative_1307_8 : e1307.diff ⟨8, by decide⟩ = e14494 := (congrArg₂ Expr.smartAdd derivative_1304_8 derivative_1306_8).trans (by with_unfolding_all rfl)

theorem derivative_1308_8 : e1308.diff ⟨8, by decide⟩ = e14497 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1307_8) (congrArg (Expr.smartMul e1307) derivative_177_8)).trans (by with_unfolding_all rfl)

theorem derivative_1309_8 : e1309.diff ⟨8, by decide⟩ = e14498 := (congrArg₂ Expr.smartAdd derivative_1303_8 derivative_1308_8).trans (by with_unfolding_all rfl)

theorem derivative_1310_8 : e1310.diff ⟨8, by decide⟩ = e14499 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1309_8) (congrArg (Expr.smartMul e1309) derivative_188_8)).trans (by with_unfolding_all rfl)

theorem derivative_1311_8 : e1311.diff ⟨8, by decide⟩ = e14500 := (congrArg₂ Expr.smartAdd derivative_1301_8 derivative_1310_8).trans (by with_unfolding_all rfl)

theorem derivative_194_9 : e194.diff ⟨9, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_9).trans (by with_unfolding_all rfl)

theorem derivative_1143_9 : e1143.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_9) (congrArg (Expr.smartMul e2) derivative_194_9)).trans (by with_unfolding_all rfl)

theorem derivative_191_9 : e191.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_9) (congrArg (Expr.smartMul e6) derivative_6_9)).trans (by with_unfolding_all rfl)

theorem derivative_192_9 : e192.diff ⟨9, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_9).trans (by with_unfolding_all rfl)

theorem derivative_193_9 : e193.diff ⟨9, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_9).trans (by with_unfolding_all rfl)

theorem derivative_1144_9 : e1144.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1143_9) (congrArg (Expr.smartMul e1143) derivative_193_9)).trans (by with_unfolding_all rfl)

theorem derivative_1145_9 : e1145.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1144_9) (congrArg (Expr.smartMul e1144) derivative_5_9)).trans (by with_unfolding_all rfl)

theorem derivative_1146_9 : e1146.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_9) (congrArg (Expr.smartMul e2) derivative_6_9)).trans (by with_unfolding_all rfl)

theorem derivative_1147_9 : e1147.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1146_9) (congrArg (Expr.smartMul e1146) derivative_7_9)).trans (by with_unfolding_all rfl)

theorem derivative_1148_9 : e1148.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1145_9 derivative_1147_9).trans (by with_unfolding_all rfl)

theorem derivative_1149_9 : e1149.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1148_9) (congrArg (Expr.smartMul e1148) derivative_10_9)).trans (by with_unfolding_all rfl)

theorem derivative_1150_9 : e1150.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1148_9) (congrArg (Expr.smartMul e1148) derivative_8_9)).trans (by with_unfolding_all rfl)

theorem derivative_1151_9 : e1151.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1150_9 derivative_1150_9).trans (by with_unfolding_all rfl)

theorem derivative_203_9 : e203.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_9) (congrArg (Expr.smartMul e30) derivative_13_9)).trans (by with_unfolding_all rfl)

theorem derivative_204_9 : e204.diff ⟨9, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_9).trans (by with_unfolding_all rfl)

theorem derivative_1152_9 : e1152.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1151_9) (congrArg (Expr.smartMul e1151) derivative_204_9)).trans (by with_unfolding_all rfl)

theorem derivative_200_9 : e200.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_9) (congrArg (Expr.smartMul e30) derivative_30_9)).trans (by with_unfolding_all rfl)

theorem derivative_201_9 : e201.diff ⟨9, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_9).trans (by with_unfolding_all rfl)

theorem derivative_202_9 : e202.diff ⟨9, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_9).trans (by with_unfolding_all rfl)

theorem derivative_1153_9 : e1153.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1152_9) (congrArg (Expr.smartMul e1152) derivative_202_9)).trans (by with_unfolding_all rfl)

theorem derivative_1154_9 : e1154.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1153_9) (congrArg (Expr.smartMul e1153) derivative_8_9)).trans (by with_unfolding_all rfl)

theorem derivative_1155_9 : e1155.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1148_9) (congrArg (Expr.smartMul e1148) derivative_31_9)).trans (by with_unfolding_all rfl)

theorem derivative_1156_9 : e1156.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_9 derivative_1155_9).trans (by with_unfolding_all rfl)

theorem derivative_1157_9 : e1157.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1156_9) (congrArg (Expr.smartMul e1156) derivative_32_9)).trans (by with_unfolding_all rfl)

theorem derivative_1158_9 : e1158.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1157_9 derivative_1157_9).trans (by with_unfolding_all rfl)

theorem derivative_1159_9 : e1159.diff ⟨9, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1158_9).trans (by with_unfolding_all rfl)

theorem derivative_1160_9 : e1160.diff ⟨9, by decide⟩ = e14501 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1159_9) (congrArg (Expr.smartMul e1159) derivative_199_9)).trans (by with_unfolding_all rfl)

theorem derivative_1161_9 : e1161.diff ⟨9, by decide⟩ = e14504 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1160_9) (congrArg (Expr.smartMul e1160) derivative_197_9)).trans (by with_unfolding_all rfl)

theorem derivative_1162_9 : e1162.diff ⟨9, by decide⟩ = e14505 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1161_9) (congrArg (Expr.smartMul e1161) derivative_68_9)).trans (by with_unfolding_all rfl)

theorem derivative_1163_9 : e1163.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1156_9) (congrArg (Expr.smartMul e1156) derivative_67_9)).trans (by with_unfolding_all rfl)

theorem derivative_1164_9 : e1164.diff ⟨9, by decide⟩ = e14506 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1163_9) (congrArg (Expr.smartMul e1163) derivative_69_9)).trans (by with_unfolding_all rfl)

theorem derivative_1165_9 : e1165.diff ⟨9, by decide⟩ = e14507 := (congrArg₂ Expr.smartAdd derivative_1162_9 derivative_1164_9).trans (by with_unfolding_all rfl)

theorem derivative_1166_9 : e1166.diff ⟨9, by decide⟩ = e14507 := (congrArg₂ Expr.smartAdd derivative_1149_9 derivative_1165_9).trans (by with_unfolding_all rfl)

theorem derivative_1167_9 : e1167.diff ⟨9, by decide⟩ = e14510 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1166_9) (congrArg (Expr.smartMul e1166) derivative_66_9)).trans (by with_unfolding_all rfl)

theorem derivative_1168_9 : e1168.diff ⟨9, by decide⟩ = e14511 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1160_9) (congrArg (Expr.smartMul e1160) derivative_42_9)).trans (by with_unfolding_all rfl)

theorem derivative_1169_9 : e1169.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1156_9) (congrArg (Expr.smartMul e1156) derivative_26_9)).trans (by with_unfolding_all rfl)

theorem derivative_1170_9 : e1170.diff ⟨9, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1169_9).trans (by with_unfolding_all rfl)

theorem derivative_1171_9 : e1171.diff ⟨9, by decide⟩ = e14511 := (congrArg₂ Expr.smartAdd derivative_1168_9 derivative_1170_9).trans (by with_unfolding_all rfl)

theorem derivative_1172_9 : e1172.diff ⟨9, by decide⟩ = e14514 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1171_9) (congrArg (Expr.smartMul e1171) derivative_52_9)).trans (by with_unfolding_all rfl)

theorem derivative_1173_9 : e1173.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1156_9) (congrArg (Expr.smartMul e1156) derivative_42_9)).trans (by with_unfolding_all rfl)

theorem derivative_1174_9 : e1174.diff ⟨9, by decide⟩ = e14515 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1160_9) (congrArg (Expr.smartMul e1160) derivative_26_9)).trans (by with_unfolding_all rfl)

theorem derivative_1175_9 : e1175.diff ⟨9, by decide⟩ = e14515 := (congrArg₂ Expr.smartAdd derivative_1173_9 derivative_1174_9).trans (by with_unfolding_all rfl)

theorem derivative_1176_9 : e1176.diff ⟨9, by decide⟩ = e14518 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1175_9) (congrArg (Expr.smartMul e1175) derivative_45_9)).trans (by with_unfolding_all rfl)

theorem derivative_1177_9 : e1177.diff ⟨9, by decide⟩ = e14519 := (congrArg₂ Expr.smartAdd derivative_1176_9 derivative_1176_9).trans (by with_unfolding_all rfl)

theorem derivative_1178_9 : e1178.diff ⟨9, by decide⟩ = e14520 := (congrArg Expr.smartNeg derivative_1177_9).trans (by with_unfolding_all rfl)

theorem derivative_1179_9 : e1179.diff ⟨9, by decide⟩ = e14523 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e214) derivative_1178_9) (congrArg (Expr.smartMul e1178) derivative_214_9)).trans (by with_unfolding_all rfl)

theorem derivative_1180_9 : e1180.diff ⟨9, by decide⟩ = e14524 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1179_9) (congrArg (Expr.smartMul e1179) derivative_42_9)).trans (by with_unfolding_all rfl)

theorem derivative_1181_9 : e1181.diff ⟨9, by decide⟩ = e14525 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1175_9) (congrArg (Expr.smartMul e1175) derivative_26_9)).trans (by with_unfolding_all rfl)

theorem derivative_1182_9 : e1182.diff ⟨9, by decide⟩ = e14526 := (congrArg₂ Expr.smartAdd derivative_1180_9 derivative_1181_9).trans (by with_unfolding_all rfl)

theorem derivative_1183_9 : e1183.diff ⟨9, by decide⟩ = e14529 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1182_9) (congrArg (Expr.smartMul e1182) derivative_56_9)).trans (by with_unfolding_all rfl)

theorem derivative_1184_9 : e1184.diff ⟨9, by decide⟩ = e14530 := (congrArg₂ Expr.smartAdd derivative_1172_9 derivative_1183_9).trans (by with_unfolding_all rfl)

theorem derivative_1185_9 : e1185.diff ⟨9, by decide⟩ = e14533 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1184_9) (congrArg (Expr.smartMul e1184) derivative_207_9)).trans (by with_unfolding_all rfl)

theorem derivative_1186_9 : e1186.diff ⟨9, by decide⟩ = e14536 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1185_9) (congrArg (Expr.smartMul e1185) derivative_63_9)).trans (by with_unfolding_all rfl)

theorem derivative_1187_9 : e1187.diff ⟨9, by decide⟩ = e14539 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1179_9) (congrArg (Expr.smartMul e1179) derivative_38_9)).trans (by with_unfolding_all rfl)

theorem derivative_1188_9 : e1188.diff ⟨9, by decide⟩ = e14542 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1160_9) (congrArg (Expr.smartMul e1160) derivative_49_9)).trans (by with_unfolding_all rfl)

theorem derivative_1189_9 : e1189.diff ⟨9, by decide⟩ = e14543 := (congrArg₂ Expr.smartAdd derivative_1187_9 derivative_1188_9).trans (by with_unfolding_all rfl)

theorem derivative_1190_9 : e1190.diff ⟨9, by decide⟩ = e14546 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1189_9) (congrArg (Expr.smartMul e1189) derivative_65_9)).trans (by with_unfolding_all rfl)

theorem derivative_1191_9 : e1191.diff ⟨9, by decide⟩ = e14547 := (congrArg₂ Expr.smartAdd derivative_1186_9 derivative_1190_9).trans (by with_unfolding_all rfl)

theorem derivative_1192_9 : e1192.diff ⟨9, by decide⟩ = e14550 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1191_9) (congrArg (Expr.smartMul e1191) derivative_71_9)).trans (by with_unfolding_all rfl)

theorem derivative_1193_9 : e1193.diff ⟨9, by decide⟩ = e14551 := (congrArg₂ Expr.smartAdd derivative_1167_9 derivative_1192_9).trans (by with_unfolding_all rfl)

theorem derivative_1194_9 : e1194.diff ⟨9, by decide⟩ = e14554 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e217) derivative_1182_9) (congrArg (Expr.smartMul e1182) derivative_217_9)).trans (by with_unfolding_all rfl)

theorem derivative_1195_9 : e1195.diff ⟨9, by decide⟩ = e14557 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1194_9) (congrArg (Expr.smartMul e1194) derivative_60_9)).trans (by with_unfolding_all rfl)

theorem derivative_1196_9 : e1196.diff ⟨9, by decide⟩ = e14558 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1175_9) (congrArg (Expr.smartMul e1175) derivative_42_9)).trans (by with_unfolding_all rfl)

theorem derivative_1197_9 : e1197.diff ⟨9, by decide⟩ = e14559 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1179_9) (congrArg (Expr.smartMul e1179) derivative_26_9)).trans (by with_unfolding_all rfl)

theorem derivative_1198_9 : e1198.diff ⟨9, by decide⟩ = e14560 := (congrArg Expr.smartNeg derivative_1197_9).trans (by with_unfolding_all rfl)

theorem derivative_1199_9 : e1199.diff ⟨9, by decide⟩ = e14561 := (congrArg₂ Expr.smartAdd derivative_1196_9 derivative_1198_9).trans (by with_unfolding_all rfl)

theorem derivative_1200_9 : e1200.diff ⟨9, by decide⟩ = e14564 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1199_9) (congrArg (Expr.smartMul e1199) derivative_61_9)).trans (by with_unfolding_all rfl)

theorem derivative_1201_9 : e1201.diff ⟨9, by decide⟩ = e14565 := (congrArg₂ Expr.smartAdd derivative_1195_9 derivative_1200_9).trans (by with_unfolding_all rfl)

theorem derivative_1202_9 : e1202.diff ⟨9, by decide⟩ = e14566 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1201_9) (congrArg (Expr.smartMul e1201) derivative_73_9)).trans (by with_unfolding_all rfl)

theorem derivative_1203_9 : e1203.diff ⟨9, by decide⟩ = e14567 := (congrArg₂ Expr.smartAdd derivative_1193_9 derivative_1202_9).trans (by with_unfolding_all rfl)

theorem derivative_1204_9 : e1204.diff ⟨9, by decide⟩ = e14570 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1201_9) (congrArg (Expr.smartMul e1201) derivative_62_9)).trans (by with_unfolding_all rfl)

theorem derivative_1205_9 : e1205.diff ⟨9, by decide⟩ = e14571 := (congrArg₂ Expr.smartAdd derivative_1204_9 derivative_1204_9).trans (by with_unfolding_all rfl)

theorem derivative_1206_9 : e1206.diff ⟨9, by decide⟩ = e14574 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1205_9) (congrArg (Expr.smartMul e1205) derivative_227_9)).trans (by with_unfolding_all rfl)

theorem derivative_1207_9 : e1207.diff ⟨9, by decide⟩ = e14577 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e225) derivative_1206_9) (congrArg (Expr.smartMul e1206) derivative_225_9)).trans (by with_unfolding_all rfl)

theorem derivative_1208_9 : e1208.diff ⟨9, by decide⟩ = e14580 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1207_9) (congrArg (Expr.smartMul e1207) derivative_62_9)).trans (by with_unfolding_all rfl)

theorem derivative_1209_9 : e1209.diff ⟨9, by decide⟩ = e14583 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1201_9) (congrArg (Expr.smartMul e1201) derivative_90_9)).trans (by with_unfolding_all rfl)

theorem derivative_1210_9 : e1210.diff ⟨9, by decide⟩ = e14584 := (congrArg₂ Expr.smartAdd derivative_1208_9 derivative_1209_9).trans (by with_unfolding_all rfl)

theorem derivative_1211_9 : e1211.diff ⟨9, by decide⟩ = e14587 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1210_9) (congrArg (Expr.smartMul e1210) derivative_91_9)).trans (by with_unfolding_all rfl)

theorem derivative_1212_9 : e1212.diff ⟨9, by decide⟩ = e14588 := (congrArg₂ Expr.smartAdd derivative_1211_9 derivative_1211_9).trans (by with_unfolding_all rfl)

theorem derivative_1213_9 : e1213.diff ⟨9, by decide⟩ = e14589 := (congrArg Expr.smartNeg derivative_1212_9).trans (by with_unfolding_all rfl)

theorem derivative_1214_9 : e1214.diff ⟨9, by decide⟩ = e14592 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e222) derivative_1213_9) (congrArg (Expr.smartMul e1213) derivative_222_9)).trans (by with_unfolding_all rfl)

theorem derivative_1215_9 : e1215.diff ⟨9, by decide⟩ = e14595 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e220) derivative_1214_9) (congrArg (Expr.smartMul e1214) derivative_220_9)).trans (by with_unfolding_all rfl)

theorem derivative_1216_9 : e1216.diff ⟨9, by decide⟩ = e14598 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1215_9) (congrArg (Expr.smartMul e1215) derivative_126_9)).trans (by with_unfolding_all rfl)

theorem derivative_1217_9 : e1217.diff ⟨9, by decide⟩ = e14599 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1210_9) (congrArg (Expr.smartMul e1210) derivative_67_9)).trans (by with_unfolding_all rfl)

theorem derivative_1218_9 : e1218.diff ⟨9, by decide⟩ = e14602 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1217_9) (congrArg (Expr.smartMul e1217) derivative_127_9)).trans (by with_unfolding_all rfl)

theorem derivative_1219_9 : e1219.diff ⟨9, by decide⟩ = e14603 := (congrArg₂ Expr.smartAdd derivative_1216_9 derivative_1218_9).trans (by with_unfolding_all rfl)

theorem derivative_1220_9 : e1220.diff ⟨9, by decide⟩ = e14604 := (congrArg₂ Expr.smartAdd derivative_1203_9 derivative_1219_9).trans (by with_unfolding_all rfl)

theorem derivative_1221_9 : e1221.diff ⟨9, by decide⟩ = e14607 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1220_9) (congrArg (Expr.smartMul e1220) derivative_125_9)).trans (by with_unfolding_all rfl)

theorem derivative_1222_9 : e1222.diff ⟨9, by decide⟩ = e14608 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1214_9) (congrArg (Expr.smartMul e1214) derivative_101_9)).trans (by with_unfolding_all rfl)

theorem derivative_1223_9 : e1223.diff ⟨9, by decide⟩ = e14609 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1210_9) (congrArg (Expr.smartMul e1210) derivative_86_9)).trans (by with_unfolding_all rfl)

theorem derivative_1224_9 : e1224.diff ⟨9, by decide⟩ = e14610 := (congrArg Expr.smartNeg derivative_1223_9).trans (by with_unfolding_all rfl)

theorem derivative_1225_9 : e1225.diff ⟨9, by decide⟩ = e14611 := (congrArg₂ Expr.smartAdd derivative_1222_9 derivative_1224_9).trans (by with_unfolding_all rfl)

theorem derivative_1226_9 : e1226.diff ⟨9, by decide⟩ = e14614 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1225_9) (congrArg (Expr.smartMul e1225) derivative_111_9)).trans (by with_unfolding_all rfl)

theorem derivative_1227_9 : e1227.diff ⟨9, by decide⟩ = e14615 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1210_9) (congrArg (Expr.smartMul e1210) derivative_101_9)).trans (by with_unfolding_all rfl)

theorem derivative_1228_9 : e1228.diff ⟨9, by decide⟩ = e14616 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1214_9) (congrArg (Expr.smartMul e1214) derivative_86_9)).trans (by with_unfolding_all rfl)

theorem derivative_1229_9 : e1229.diff ⟨9, by decide⟩ = e14617 := (congrArg₂ Expr.smartAdd derivative_1227_9 derivative_1228_9).trans (by with_unfolding_all rfl)

theorem derivative_1230_9 : e1230.diff ⟨9, by decide⟩ = e14620 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1229_9) (congrArg (Expr.smartMul e1229) derivative_104_9)).trans (by with_unfolding_all rfl)

theorem derivative_1231_9 : e1231.diff ⟨9, by decide⟩ = e14621 := (congrArg₂ Expr.smartAdd derivative_1230_9 derivative_1230_9).trans (by with_unfolding_all rfl)

theorem derivative_1232_9 : e1232.diff ⟨9, by decide⟩ = e14622 := (congrArg Expr.smartNeg derivative_1231_9).trans (by with_unfolding_all rfl)

theorem derivative_1233_9 : e1233.diff ⟨9, by decide⟩ = e14625 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e237) derivative_1232_9) (congrArg (Expr.smartMul e1232) derivative_237_9)).trans (by with_unfolding_all rfl)

theorem derivative_1234_9 : e1234.diff ⟨9, by decide⟩ = e14626 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1233_9) (congrArg (Expr.smartMul e1233) derivative_101_9)).trans (by with_unfolding_all rfl)

theorem derivative_1235_9 : e1235.diff ⟨9, by decide⟩ = e14627 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1229_9) (congrArg (Expr.smartMul e1229) derivative_86_9)).trans (by with_unfolding_all rfl)

theorem derivative_1236_9 : e1236.diff ⟨9, by decide⟩ = e14628 := (congrArg₂ Expr.smartAdd derivative_1234_9 derivative_1235_9).trans (by with_unfolding_all rfl)

theorem derivative_1237_9 : e1237.diff ⟨9, by decide⟩ = e14631 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1236_9) (congrArg (Expr.smartMul e1236) derivative_115_9)).trans (by with_unfolding_all rfl)

theorem derivative_1238_9 : e1238.diff ⟨9, by decide⟩ = e14632 := (congrArg₂ Expr.smartAdd derivative_1226_9 derivative_1237_9).trans (by with_unfolding_all rfl)

theorem derivative_1239_9 : e1239.diff ⟨9, by decide⟩ = e14635 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e230) derivative_1238_9) (congrArg (Expr.smartMul e1238) derivative_230_9)).trans (by with_unfolding_all rfl)

theorem derivative_1240_9 : e1240.diff ⟨9, by decide⟩ = e14638 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1239_9) (congrArg (Expr.smartMul e1239) derivative_122_9)).trans (by with_unfolding_all rfl)

theorem derivative_1241_9 : e1241.diff ⟨9, by decide⟩ = e14641 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1233_9) (congrArg (Expr.smartMul e1233) derivative_97_9)).trans (by with_unfolding_all rfl)

theorem derivative_1242_9 : e1242.diff ⟨9, by decide⟩ = e14644 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1214_9) (congrArg (Expr.smartMul e1214) derivative_108_9)).trans (by with_unfolding_all rfl)

theorem derivative_1243_9 : e1243.diff ⟨9, by decide⟩ = e14645 := (congrArg₂ Expr.smartAdd derivative_1241_9 derivative_1242_9).trans (by with_unfolding_all rfl)

theorem derivative_1244_9 : e1244.diff ⟨9, by decide⟩ = e14648 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1243_9) (congrArg (Expr.smartMul e1243) derivative_124_9)).trans (by with_unfolding_all rfl)

theorem derivative_1245_9 : e1245.diff ⟨9, by decide⟩ = e14649 := (congrArg₂ Expr.smartAdd derivative_1240_9 derivative_1244_9).trans (by with_unfolding_all rfl)

theorem derivative_1246_9 : e1246.diff ⟨9, by decide⟩ = e14652 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1245_9) (congrArg (Expr.smartMul e1245) derivative_129_9)).trans (by with_unfolding_all rfl)

theorem derivative_1247_9 : e1247.diff ⟨9, by decide⟩ = e14653 := (congrArg₂ Expr.smartAdd derivative_1221_9 derivative_1246_9).trans (by with_unfolding_all rfl)

theorem derivative_1248_9 : e1248.diff ⟨9, by decide⟩ = e14656 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e240) derivative_1236_9) (congrArg (Expr.smartMul e1236) derivative_240_9)).trans (by with_unfolding_all rfl)

theorem derivative_1249_9 : e1249.diff ⟨9, by decide⟩ = e14659 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1248_9) (congrArg (Expr.smartMul e1248) derivative_119_9)).trans (by with_unfolding_all rfl)

theorem derivative_1250_9 : e1250.diff ⟨9, by decide⟩ = e14660 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1229_9) (congrArg (Expr.smartMul e1229) derivative_101_9)).trans (by with_unfolding_all rfl)

theorem derivative_1251_9 : e1251.diff ⟨9, by decide⟩ = e14661 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1233_9) (congrArg (Expr.smartMul e1233) derivative_86_9)).trans (by with_unfolding_all rfl)

theorem derivative_1252_9 : e1252.diff ⟨9, by decide⟩ = e14662 := (congrArg Expr.smartNeg derivative_1251_9).trans (by with_unfolding_all rfl)

theorem derivative_1253_9 : e1253.diff ⟨9, by decide⟩ = e14663 := (congrArg₂ Expr.smartAdd derivative_1250_9 derivative_1252_9).trans (by with_unfolding_all rfl)

theorem derivative_1254_9 : e1254.diff ⟨9, by decide⟩ = e14666 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1253_9) (congrArg (Expr.smartMul e1253) derivative_120_9)).trans (by with_unfolding_all rfl)

theorem derivative_1255_9 : e1255.diff ⟨9, by decide⟩ = e14667 := (congrArg₂ Expr.smartAdd derivative_1249_9 derivative_1254_9).trans (by with_unfolding_all rfl)

theorem derivative_1256_9 : e1256.diff ⟨9, by decide⟩ = e14668 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1255_9) (congrArg (Expr.smartMul e1255) derivative_73_9)).trans (by with_unfolding_all rfl)

theorem derivative_1257_9 : e1257.diff ⟨9, by decide⟩ = e14669 := (congrArg₂ Expr.smartAdd derivative_1247_9 derivative_1256_9).trans (by with_unfolding_all rfl)

theorem derivative_1258_9 : e1258.diff ⟨9, by decide⟩ = e14672 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1255_9) (congrArg (Expr.smartMul e1255) derivative_121_9)).trans (by with_unfolding_all rfl)

theorem derivative_1259_9 : e1259.diff ⟨9, by decide⟩ = e14673 := (congrArg₂ Expr.smartAdd derivative_1258_9 derivative_1258_9).trans (by with_unfolding_all rfl)

theorem derivative_1260_9 : e1260.diff ⟨9, by decide⟩ = e14676 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e250) derivative_1259_9) (congrArg (Expr.smartMul e1259) derivative_250_9)).trans (by with_unfolding_all rfl)

theorem derivative_1261_9 : e1261.diff ⟨9, by decide⟩ = e14679 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1260_9) (congrArg (Expr.smartMul e1260) derivative_248_9)).trans (by with_unfolding_all rfl)

theorem derivative_1262_9 : e1262.diff ⟨9, by decide⟩ = e14682 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1261_9) (congrArg (Expr.smartMul e1261) derivative_121_9)).trans (by with_unfolding_all rfl)

theorem derivative_1263_9 : e1263.diff ⟨9, by decide⟩ = e14685 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1255_9) (congrArg (Expr.smartMul e1255) derivative_147_9)).trans (by with_unfolding_all rfl)

theorem derivative_1264_9 : e1264.diff ⟨9, by decide⟩ = e14686 := (congrArg₂ Expr.smartAdd derivative_1262_9 derivative_1263_9).trans (by with_unfolding_all rfl)

theorem derivative_1265_9 : e1265.diff ⟨9, by decide⟩ = e14689 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1264_9) (congrArg (Expr.smartMul e1264) derivative_148_9)).trans (by with_unfolding_all rfl)

theorem derivative_1266_9 : e1266.diff ⟨9, by decide⟩ = e14690 := (congrArg₂ Expr.smartAdd derivative_1265_9 derivative_1265_9).trans (by with_unfolding_all rfl)

theorem derivative_1267_9 : e1267.diff ⟨9, by decide⟩ = e14691 := (congrArg Expr.smartNeg derivative_1266_9).trans (by with_unfolding_all rfl)

theorem derivative_1268_9 : e1268.diff ⟨9, by decide⟩ = e14694 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1267_9) (congrArg (Expr.smartMul e1267) derivative_245_9)).trans (by with_unfolding_all rfl)

theorem derivative_1269_9 : e1269.diff ⟨9, by decide⟩ = e14697 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1268_9) (congrArg (Expr.smartMul e1268) derivative_243_9)).trans (by with_unfolding_all rfl)

theorem derivative_1270_9 : e1270.diff ⟨9, by decide⟩ = e14700 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1269_9) (congrArg (Expr.smartMul e1269) derivative_183_9)).trans (by with_unfolding_all rfl)

theorem derivative_1271_9 : e1271.diff ⟨9, by decide⟩ = e14701 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1264_9) (congrArg (Expr.smartMul e1264) derivative_67_9)).trans (by with_unfolding_all rfl)

theorem derivative_1272_9 : e1272.diff ⟨9, by decide⟩ = e14704 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1271_9) (congrArg (Expr.smartMul e1271) derivative_184_9)).trans (by with_unfolding_all rfl)

theorem derivative_1273_9 : e1273.diff ⟨9, by decide⟩ = e14705 := (congrArg₂ Expr.smartAdd derivative_1270_9 derivative_1272_9).trans (by with_unfolding_all rfl)

theorem derivative_1274_9 : e1274.diff ⟨9, by decide⟩ = e14706 := (congrArg₂ Expr.smartAdd derivative_1257_9 derivative_1273_9).trans (by with_unfolding_all rfl)

theorem derivative_1275_9 : e1275.diff ⟨9, by decide⟩ = e14709 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1274_9) (congrArg (Expr.smartMul e1274) derivative_182_9)).trans (by with_unfolding_all rfl)

theorem derivative_1276_9 : e1276.diff ⟨9, by decide⟩ = e14710 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1268_9) (congrArg (Expr.smartMul e1268) derivative_158_9)).trans (by with_unfolding_all rfl)

theorem derivative_1277_9 : e1277.diff ⟨9, by decide⟩ = e14711 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1264_9) (congrArg (Expr.smartMul e1264) derivative_143_9)).trans (by with_unfolding_all rfl)

theorem derivative_1278_9 : e1278.diff ⟨9, by decide⟩ = e14712 := (congrArg Expr.smartNeg derivative_1277_9).trans (by with_unfolding_all rfl)

theorem derivative_1279_9 : e1279.diff ⟨9, by decide⟩ = e14713 := (congrArg₂ Expr.smartAdd derivative_1276_9 derivative_1278_9).trans (by with_unfolding_all rfl)

theorem derivative_1280_9 : e1280.diff ⟨9, by decide⟩ = e14716 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1279_9) (congrArg (Expr.smartMul e1279) derivative_168_9)).trans (by with_unfolding_all rfl)

theorem derivative_1281_9 : e1281.diff ⟨9, by decide⟩ = e14717 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1264_9) (congrArg (Expr.smartMul e1264) derivative_158_9)).trans (by with_unfolding_all rfl)

theorem derivative_1282_9 : e1282.diff ⟨9, by decide⟩ = e14718 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1268_9) (congrArg (Expr.smartMul e1268) derivative_143_9)).trans (by with_unfolding_all rfl)

theorem derivative_1283_9 : e1283.diff ⟨9, by decide⟩ = e14719 := (congrArg₂ Expr.smartAdd derivative_1281_9 derivative_1282_9).trans (by with_unfolding_all rfl)

theorem derivative_1284_9 : e1284.diff ⟨9, by decide⟩ = e14722 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1283_9) (congrArg (Expr.smartMul e1283) derivative_161_9)).trans (by with_unfolding_all rfl)

theorem derivative_1285_9 : e1285.diff ⟨9, by decide⟩ = e14723 := (congrArg₂ Expr.smartAdd derivative_1284_9 derivative_1284_9).trans (by with_unfolding_all rfl)

theorem derivative_1286_9 : e1286.diff ⟨9, by decide⟩ = e14724 := (congrArg Expr.smartNeg derivative_1285_9).trans (by with_unfolding_all rfl)

theorem derivative_1287_9 : e1287.diff ⟨9, by decide⟩ = e14727 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1286_9) (congrArg (Expr.smartMul e1286) derivative_260_9)).trans (by with_unfolding_all rfl)

theorem derivative_1288_9 : e1288.diff ⟨9, by decide⟩ = e14728 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1287_9) (congrArg (Expr.smartMul e1287) derivative_158_9)).trans (by with_unfolding_all rfl)

theorem derivative_1289_9 : e1289.diff ⟨9, by decide⟩ = e14729 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1283_9) (congrArg (Expr.smartMul e1283) derivative_143_9)).trans (by with_unfolding_all rfl)

theorem derivative_1290_9 : e1290.diff ⟨9, by decide⟩ = e14730 := (congrArg₂ Expr.smartAdd derivative_1288_9 derivative_1289_9).trans (by with_unfolding_all rfl)

theorem derivative_1291_9 : e1291.diff ⟨9, by decide⟩ = e14733 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1290_9) (congrArg (Expr.smartMul e1290) derivative_172_9)).trans (by with_unfolding_all rfl)

theorem derivative_1292_9 : e1292.diff ⟨9, by decide⟩ = e14734 := (congrArg₂ Expr.smartAdd derivative_1280_9 derivative_1291_9).trans (by with_unfolding_all rfl)

theorem derivative_1293_9 : e1293.diff ⟨9, by decide⟩ = e14737 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1292_9) (congrArg (Expr.smartMul e1292) derivative_253_9)).trans (by with_unfolding_all rfl)

theorem derivative_1294_9 : e1294.diff ⟨9, by decide⟩ = e14740 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1293_9) (congrArg (Expr.smartMul e1293) derivative_179_9)).trans (by with_unfolding_all rfl)

theorem derivative_1295_9 : e1295.diff ⟨9, by decide⟩ = e14743 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1287_9) (congrArg (Expr.smartMul e1287) derivative_154_9)).trans (by with_unfolding_all rfl)

theorem derivative_1296_9 : e1296.diff ⟨9, by decide⟩ = e14746 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1268_9) (congrArg (Expr.smartMul e1268) derivative_165_9)).trans (by with_unfolding_all rfl)

theorem derivative_1297_9 : e1297.diff ⟨9, by decide⟩ = e14747 := (congrArg₂ Expr.smartAdd derivative_1295_9 derivative_1296_9).trans (by with_unfolding_all rfl)

theorem derivative_1298_9 : e1298.diff ⟨9, by decide⟩ = e14750 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1297_9) (congrArg (Expr.smartMul e1297) derivative_181_9)).trans (by with_unfolding_all rfl)

theorem derivative_1299_9 : e1299.diff ⟨9, by decide⟩ = e14751 := (congrArg₂ Expr.smartAdd derivative_1294_9 derivative_1298_9).trans (by with_unfolding_all rfl)

theorem derivative_1300_9 : e1300.diff ⟨9, by decide⟩ = e14754 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1299_9) (congrArg (Expr.smartMul e1299) derivative_186_9)).trans (by with_unfolding_all rfl)

theorem derivative_1301_9 : e1301.diff ⟨9, by decide⟩ = e14755 := (congrArg₂ Expr.smartAdd derivative_1275_9 derivative_1300_9).trans (by with_unfolding_all rfl)

theorem derivative_1302_9 : e1302.diff ⟨9, by decide⟩ = e14758 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1290_9) (congrArg (Expr.smartMul e1290) derivative_263_9)).trans (by with_unfolding_all rfl)

theorem derivative_1303_9 : e1303.diff ⟨9, by decide⟩ = e14761 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1302_9) (congrArg (Expr.smartMul e1302) derivative_176_9)).trans (by with_unfolding_all rfl)

theorem derivative_1304_9 : e1304.diff ⟨9, by decide⟩ = e14762 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1283_9) (congrArg (Expr.smartMul e1283) derivative_158_9)).trans (by with_unfolding_all rfl)

theorem derivative_1305_9 : e1305.diff ⟨9, by decide⟩ = e14763 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1287_9) (congrArg (Expr.smartMul e1287) derivative_143_9)).trans (by with_unfolding_all rfl)

theorem derivative_1306_9 : e1306.diff ⟨9, by decide⟩ = e14764 := (congrArg Expr.smartNeg derivative_1305_9).trans (by with_unfolding_all rfl)

theorem derivative_1307_9 : e1307.diff ⟨9, by decide⟩ = e14765 := (congrArg₂ Expr.smartAdd derivative_1304_9 derivative_1306_9).trans (by with_unfolding_all rfl)

theorem derivative_1308_9 : e1308.diff ⟨9, by decide⟩ = e14768 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1307_9) (congrArg (Expr.smartMul e1307) derivative_177_9)).trans (by with_unfolding_all rfl)

theorem derivative_1309_9 : e1309.diff ⟨9, by decide⟩ = e14769 := (congrArg₂ Expr.smartAdd derivative_1303_9 derivative_1308_9).trans (by with_unfolding_all rfl)

theorem derivative_1310_9 : e1310.diff ⟨9, by decide⟩ = e14770 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1309_9) (congrArg (Expr.smartMul e1309) derivative_188_9)).trans (by with_unfolding_all rfl)

theorem derivative_1311_9 : e1311.diff ⟨9, by decide⟩ = e14771 := (congrArg₂ Expr.smartAdd derivative_1301_9 derivative_1310_9).trans (by with_unfolding_all rfl)

theorem derivative_194_10 : e194.diff ⟨10, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_10).trans (by with_unfolding_all rfl)

theorem derivative_1143_10 : e1143.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_10) (congrArg (Expr.smartMul e2) derivative_194_10)).trans (by with_unfolding_all rfl)

theorem derivative_191_10 : e191.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_10) (congrArg (Expr.smartMul e6) derivative_6_10)).trans (by with_unfolding_all rfl)

theorem derivative_192_10 : e192.diff ⟨10, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_10).trans (by with_unfolding_all rfl)

theorem derivative_193_10 : e193.diff ⟨10, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_10).trans (by with_unfolding_all rfl)

theorem derivative_1144_10 : e1144.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1143_10) (congrArg (Expr.smartMul e1143) derivative_193_10)).trans (by with_unfolding_all rfl)

theorem derivative_1145_10 : e1145.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1144_10) (congrArg (Expr.smartMul e1144) derivative_5_10)).trans (by with_unfolding_all rfl)

theorem derivative_1146_10 : e1146.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_10) (congrArg (Expr.smartMul e2) derivative_6_10)).trans (by with_unfolding_all rfl)

theorem derivative_1147_10 : e1147.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1146_10) (congrArg (Expr.smartMul e1146) derivative_7_10)).trans (by with_unfolding_all rfl)

theorem derivative_1148_10 : e1148.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1145_10 derivative_1147_10).trans (by with_unfolding_all rfl)

theorem derivative_1149_10 : e1149.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1148_10) (congrArg (Expr.smartMul e1148) derivative_10_10)).trans (by with_unfolding_all rfl)

theorem derivative_1150_10 : e1150.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1148_10) (congrArg (Expr.smartMul e1148) derivative_8_10)).trans (by with_unfolding_all rfl)

theorem derivative_1151_10 : e1151.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1150_10 derivative_1150_10).trans (by with_unfolding_all rfl)

theorem derivative_203_10 : e203.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_10) (congrArg (Expr.smartMul e30) derivative_13_10)).trans (by with_unfolding_all rfl)

theorem derivative_204_10 : e204.diff ⟨10, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_10).trans (by with_unfolding_all rfl)

theorem derivative_1152_10 : e1152.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1151_10) (congrArg (Expr.smartMul e1151) derivative_204_10)).trans (by with_unfolding_all rfl)

theorem derivative_200_10 : e200.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_10) (congrArg (Expr.smartMul e30) derivative_30_10)).trans (by with_unfolding_all rfl)

theorem derivative_201_10 : e201.diff ⟨10, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_10).trans (by with_unfolding_all rfl)

theorem derivative_202_10 : e202.diff ⟨10, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_10).trans (by with_unfolding_all rfl)

theorem derivative_1153_10 : e1153.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1152_10) (congrArg (Expr.smartMul e1152) derivative_202_10)).trans (by with_unfolding_all rfl)

theorem derivative_1154_10 : e1154.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1153_10) (congrArg (Expr.smartMul e1153) derivative_8_10)).trans (by with_unfolding_all rfl)

theorem derivative_1155_10 : e1155.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1148_10) (congrArg (Expr.smartMul e1148) derivative_31_10)).trans (by with_unfolding_all rfl)

theorem derivative_1156_10 : e1156.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_10 derivative_1155_10).trans (by with_unfolding_all rfl)

theorem derivative_1157_10 : e1157.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1156_10) (congrArg (Expr.smartMul e1156) derivative_32_10)).trans (by with_unfolding_all rfl)

theorem derivative_1158_10 : e1158.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1157_10 derivative_1157_10).trans (by with_unfolding_all rfl)

theorem derivative_1159_10 : e1159.diff ⟨10, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1158_10).trans (by with_unfolding_all rfl)

theorem derivative_1160_10 : e1160.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1159_10) (congrArg (Expr.smartMul e1159) derivative_199_10)).trans (by with_unfolding_all rfl)

theorem derivative_1161_10 : e1161.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1160_10) (congrArg (Expr.smartMul e1160) derivative_197_10)).trans (by with_unfolding_all rfl)

theorem derivative_1162_10 : e1162.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1161_10) (congrArg (Expr.smartMul e1161) derivative_68_10)).trans (by with_unfolding_all rfl)

theorem derivative_1163_10 : e1163.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1156_10) (congrArg (Expr.smartMul e1156) derivative_67_10)).trans (by with_unfolding_all rfl)

theorem derivative_1164_10 : e1164.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1163_10) (congrArg (Expr.smartMul e1163) derivative_69_10)).trans (by with_unfolding_all rfl)

theorem derivative_1165_10 : e1165.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1162_10 derivative_1164_10).trans (by with_unfolding_all rfl)

theorem derivative_1166_10 : e1166.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1149_10 derivative_1165_10).trans (by with_unfolding_all rfl)

theorem derivative_1167_10 : e1167.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1166_10) (congrArg (Expr.smartMul e1166) derivative_66_10)).trans (by with_unfolding_all rfl)

theorem derivative_1168_10 : e1168.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1160_10) (congrArg (Expr.smartMul e1160) derivative_42_10)).trans (by with_unfolding_all rfl)

theorem derivative_1169_10 : e1169.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1156_10) (congrArg (Expr.smartMul e1156) derivative_26_10)).trans (by with_unfolding_all rfl)

theorem derivative_1170_10 : e1170.diff ⟨10, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1169_10).trans (by with_unfolding_all rfl)

theorem derivative_1171_10 : e1171.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1168_10 derivative_1170_10).trans (by with_unfolding_all rfl)

theorem derivative_1172_10 : e1172.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1171_10) (congrArg (Expr.smartMul e1171) derivative_52_10)).trans (by with_unfolding_all rfl)

theorem derivative_1173_10 : e1173.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1156_10) (congrArg (Expr.smartMul e1156) derivative_42_10)).trans (by with_unfolding_all rfl)

theorem derivative_1174_10 : e1174.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1160_10) (congrArg (Expr.smartMul e1160) derivative_26_10)).trans (by with_unfolding_all rfl)

theorem derivative_1175_10 : e1175.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_10 derivative_1174_10).trans (by with_unfolding_all rfl)

theorem derivative_1176_10 : e1176.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1175_10) (congrArg (Expr.smartMul e1175) derivative_45_10)).trans (by with_unfolding_all rfl)

theorem derivative_1177_10 : e1177.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1176_10 derivative_1176_10).trans (by with_unfolding_all rfl)

theorem derivative_1178_10 : e1178.diff ⟨10, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1177_10).trans (by with_unfolding_all rfl)

theorem derivative_1179_10 : e1179.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e214) derivative_1178_10) (congrArg (Expr.smartMul e1178) derivative_214_10)).trans (by with_unfolding_all rfl)

theorem derivative_1180_10 : e1180.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1179_10) (congrArg (Expr.smartMul e1179) derivative_42_10)).trans (by with_unfolding_all rfl)

theorem derivative_1181_10 : e1181.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1175_10) (congrArg (Expr.smartMul e1175) derivative_26_10)).trans (by with_unfolding_all rfl)

theorem derivative_1182_10 : e1182.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1180_10 derivative_1181_10).trans (by with_unfolding_all rfl)

theorem derivative_1183_10 : e1183.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1182_10) (congrArg (Expr.smartMul e1182) derivative_56_10)).trans (by with_unfolding_all rfl)

theorem derivative_1184_10 : e1184.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1172_10 derivative_1183_10).trans (by with_unfolding_all rfl)

theorem derivative_1185_10 : e1185.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1184_10) (congrArg (Expr.smartMul e1184) derivative_207_10)).trans (by with_unfolding_all rfl)

theorem derivative_1186_10 : e1186.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1185_10) (congrArg (Expr.smartMul e1185) derivative_63_10)).trans (by with_unfolding_all rfl)

theorem derivative_1187_10 : e1187.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1179_10) (congrArg (Expr.smartMul e1179) derivative_38_10)).trans (by with_unfolding_all rfl)

theorem derivative_1188_10 : e1188.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1160_10) (congrArg (Expr.smartMul e1160) derivative_49_10)).trans (by with_unfolding_all rfl)

theorem derivative_1189_10 : e1189.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1187_10 derivative_1188_10).trans (by with_unfolding_all rfl)

theorem derivative_1190_10 : e1190.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1189_10) (congrArg (Expr.smartMul e1189) derivative_65_10)).trans (by with_unfolding_all rfl)

theorem derivative_1191_10 : e1191.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1186_10 derivative_1190_10).trans (by with_unfolding_all rfl)

theorem derivative_1192_10 : e1192.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1191_10) (congrArg (Expr.smartMul e1191) derivative_71_10)).trans (by with_unfolding_all rfl)

theorem derivative_1193_10 : e1193.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1167_10 derivative_1192_10).trans (by with_unfolding_all rfl)

theorem derivative_1194_10 : e1194.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e217) derivative_1182_10) (congrArg (Expr.smartMul e1182) derivative_217_10)).trans (by with_unfolding_all rfl)

theorem derivative_1195_10 : e1195.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1194_10) (congrArg (Expr.smartMul e1194) derivative_60_10)).trans (by with_unfolding_all rfl)

theorem derivative_1196_10 : e1196.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1175_10) (congrArg (Expr.smartMul e1175) derivative_42_10)).trans (by with_unfolding_all rfl)

theorem derivative_1197_10 : e1197.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1179_10) (congrArg (Expr.smartMul e1179) derivative_26_10)).trans (by with_unfolding_all rfl)

theorem derivative_1198_10 : e1198.diff ⟨10, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1197_10).trans (by with_unfolding_all rfl)

theorem derivative_1199_10 : e1199.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1196_10 derivative_1198_10).trans (by with_unfolding_all rfl)

theorem derivative_1200_10 : e1200.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1199_10) (congrArg (Expr.smartMul e1199) derivative_61_10)).trans (by with_unfolding_all rfl)

theorem derivative_1201_10 : e1201.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1195_10 derivative_1200_10).trans (by with_unfolding_all rfl)

theorem derivative_1202_10 : e1202.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1201_10) (congrArg (Expr.smartMul e1201) derivative_73_10)).trans (by with_unfolding_all rfl)

theorem derivative_1203_10 : e1203.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_10 derivative_1202_10).trans (by with_unfolding_all rfl)

theorem derivative_1204_10 : e1204.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1201_10) (congrArg (Expr.smartMul e1201) derivative_62_10)).trans (by with_unfolding_all rfl)

theorem derivative_1205_10 : e1205.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1204_10 derivative_1204_10).trans (by with_unfolding_all rfl)

theorem derivative_1206_10 : e1206.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1205_10) (congrArg (Expr.smartMul e1205) derivative_227_10)).trans (by with_unfolding_all rfl)

theorem derivative_1207_10 : e1207.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e225) derivative_1206_10) (congrArg (Expr.smartMul e1206) derivative_225_10)).trans (by with_unfolding_all rfl)

theorem derivative_1208_10 : e1208.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1207_10) (congrArg (Expr.smartMul e1207) derivative_62_10)).trans (by with_unfolding_all rfl)

theorem derivative_1209_10 : e1209.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1201_10) (congrArg (Expr.smartMul e1201) derivative_90_10)).trans (by with_unfolding_all rfl)

theorem derivative_1210_10 : e1210.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_10 derivative_1209_10).trans (by with_unfolding_all rfl)

theorem derivative_1211_10 : e1211.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1210_10) (congrArg (Expr.smartMul e1210) derivative_91_10)).trans (by with_unfolding_all rfl)

theorem derivative_1212_10 : e1212.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1211_10 derivative_1211_10).trans (by with_unfolding_all rfl)

theorem derivative_1213_10 : e1213.diff ⟨10, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1212_10).trans (by with_unfolding_all rfl)

theorem derivative_1214_10 : e1214.diff ⟨10, by decide⟩ = e14772 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e222) derivative_1213_10) (congrArg (Expr.smartMul e1213) derivative_222_10)).trans (by with_unfolding_all rfl)

theorem derivative_1215_10 : e1215.diff ⟨10, by decide⟩ = e14775 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e220) derivative_1214_10) (congrArg (Expr.smartMul e1214) derivative_220_10)).trans (by with_unfolding_all rfl)

theorem derivative_1216_10 : e1216.diff ⟨10, by decide⟩ = e14776 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1215_10) (congrArg (Expr.smartMul e1215) derivative_126_10)).trans (by with_unfolding_all rfl)

theorem derivative_1217_10 : e1217.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1210_10) (congrArg (Expr.smartMul e1210) derivative_67_10)).trans (by with_unfolding_all rfl)

theorem derivative_1218_10 : e1218.diff ⟨10, by decide⟩ = e14777 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1217_10) (congrArg (Expr.smartMul e1217) derivative_127_10)).trans (by with_unfolding_all rfl)

theorem derivative_1219_10 : e1219.diff ⟨10, by decide⟩ = e14778 := (congrArg₂ Expr.smartAdd derivative_1216_10 derivative_1218_10).trans (by with_unfolding_all rfl)

theorem derivative_1220_10 : e1220.diff ⟨10, by decide⟩ = e14778 := (congrArg₂ Expr.smartAdd derivative_1203_10 derivative_1219_10).trans (by with_unfolding_all rfl)

theorem derivative_1221_10 : e1221.diff ⟨10, by decide⟩ = e14781 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1220_10) (congrArg (Expr.smartMul e1220) derivative_125_10)).trans (by with_unfolding_all rfl)

theorem derivative_1222_10 : e1222.diff ⟨10, by decide⟩ = e14782 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1214_10) (congrArg (Expr.smartMul e1214) derivative_101_10)).trans (by with_unfolding_all rfl)

theorem derivative_1223_10 : e1223.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1210_10) (congrArg (Expr.smartMul e1210) derivative_86_10)).trans (by with_unfolding_all rfl)

theorem derivative_1224_10 : e1224.diff ⟨10, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1223_10).trans (by with_unfolding_all rfl)

theorem derivative_1225_10 : e1225.diff ⟨10, by decide⟩ = e14782 := (congrArg₂ Expr.smartAdd derivative_1222_10 derivative_1224_10).trans (by with_unfolding_all rfl)

theorem derivative_1226_10 : e1226.diff ⟨10, by decide⟩ = e14785 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1225_10) (congrArg (Expr.smartMul e1225) derivative_111_10)).trans (by with_unfolding_all rfl)

theorem derivative_1227_10 : e1227.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1210_10) (congrArg (Expr.smartMul e1210) derivative_101_10)).trans (by with_unfolding_all rfl)

theorem derivative_1228_10 : e1228.diff ⟨10, by decide⟩ = e14786 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1214_10) (congrArg (Expr.smartMul e1214) derivative_86_10)).trans (by with_unfolding_all rfl)

theorem derivative_1229_10 : e1229.diff ⟨10, by decide⟩ = e14786 := (congrArg₂ Expr.smartAdd derivative_1227_10 derivative_1228_10).trans (by with_unfolding_all rfl)

theorem derivative_1230_10 : e1230.diff ⟨10, by decide⟩ = e14789 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1229_10) (congrArg (Expr.smartMul e1229) derivative_104_10)).trans (by with_unfolding_all rfl)

theorem derivative_1231_10 : e1231.diff ⟨10, by decide⟩ = e14790 := (congrArg₂ Expr.smartAdd derivative_1230_10 derivative_1230_10).trans (by with_unfolding_all rfl)

theorem derivative_1232_10 : e1232.diff ⟨10, by decide⟩ = e14791 := (congrArg Expr.smartNeg derivative_1231_10).trans (by with_unfolding_all rfl)

theorem derivative_1233_10 : e1233.diff ⟨10, by decide⟩ = e14794 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e237) derivative_1232_10) (congrArg (Expr.smartMul e1232) derivative_237_10)).trans (by with_unfolding_all rfl)

theorem derivative_1234_10 : e1234.diff ⟨10, by decide⟩ = e14795 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1233_10) (congrArg (Expr.smartMul e1233) derivative_101_10)).trans (by with_unfolding_all rfl)

theorem derivative_1235_10 : e1235.diff ⟨10, by decide⟩ = e14796 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1229_10) (congrArg (Expr.smartMul e1229) derivative_86_10)).trans (by with_unfolding_all rfl)

theorem derivative_1236_10 : e1236.diff ⟨10, by decide⟩ = e14797 := (congrArg₂ Expr.smartAdd derivative_1234_10 derivative_1235_10).trans (by with_unfolding_all rfl)

theorem derivative_1237_10 : e1237.diff ⟨10, by decide⟩ = e14800 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1236_10) (congrArg (Expr.smartMul e1236) derivative_115_10)).trans (by with_unfolding_all rfl)

theorem derivative_1238_10 : e1238.diff ⟨10, by decide⟩ = e14801 := (congrArg₂ Expr.smartAdd derivative_1226_10 derivative_1237_10).trans (by with_unfolding_all rfl)

theorem derivative_1239_10 : e1239.diff ⟨10, by decide⟩ = e14804 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e230) derivative_1238_10) (congrArg (Expr.smartMul e1238) derivative_230_10)).trans (by with_unfolding_all rfl)

theorem derivative_1240_10 : e1240.diff ⟨10, by decide⟩ = e14807 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1239_10) (congrArg (Expr.smartMul e1239) derivative_122_10)).trans (by with_unfolding_all rfl)

theorem derivative_1241_10 : e1241.diff ⟨10, by decide⟩ = e14810 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1233_10) (congrArg (Expr.smartMul e1233) derivative_97_10)).trans (by with_unfolding_all rfl)

theorem derivative_1242_10 : e1242.diff ⟨10, by decide⟩ = e14813 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1214_10) (congrArg (Expr.smartMul e1214) derivative_108_10)).trans (by with_unfolding_all rfl)

theorem derivative_1243_10 : e1243.diff ⟨10, by decide⟩ = e14814 := (congrArg₂ Expr.smartAdd derivative_1241_10 derivative_1242_10).trans (by with_unfolding_all rfl)

theorem derivative_1244_10 : e1244.diff ⟨10, by decide⟩ = e14817 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1243_10) (congrArg (Expr.smartMul e1243) derivative_124_10)).trans (by with_unfolding_all rfl)

theorem derivative_1245_10 : e1245.diff ⟨10, by decide⟩ = e14818 := (congrArg₂ Expr.smartAdd derivative_1240_10 derivative_1244_10).trans (by with_unfolding_all rfl)

theorem derivative_1246_10 : e1246.diff ⟨10, by decide⟩ = e14821 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1245_10) (congrArg (Expr.smartMul e1245) derivative_129_10)).trans (by with_unfolding_all rfl)

theorem derivative_1247_10 : e1247.diff ⟨10, by decide⟩ = e14822 := (congrArg₂ Expr.smartAdd derivative_1221_10 derivative_1246_10).trans (by with_unfolding_all rfl)

theorem derivative_1248_10 : e1248.diff ⟨10, by decide⟩ = e14825 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e240) derivative_1236_10) (congrArg (Expr.smartMul e1236) derivative_240_10)).trans (by with_unfolding_all rfl)

theorem derivative_1249_10 : e1249.diff ⟨10, by decide⟩ = e14828 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1248_10) (congrArg (Expr.smartMul e1248) derivative_119_10)).trans (by with_unfolding_all rfl)

theorem derivative_1250_10 : e1250.diff ⟨10, by decide⟩ = e14829 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1229_10) (congrArg (Expr.smartMul e1229) derivative_101_10)).trans (by with_unfolding_all rfl)

theorem derivative_1251_10 : e1251.diff ⟨10, by decide⟩ = e14830 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1233_10) (congrArg (Expr.smartMul e1233) derivative_86_10)).trans (by with_unfolding_all rfl)

theorem derivative_1252_10 : e1252.diff ⟨10, by decide⟩ = e14831 := (congrArg Expr.smartNeg derivative_1251_10).trans (by with_unfolding_all rfl)

theorem derivative_1253_10 : e1253.diff ⟨10, by decide⟩ = e14832 := (congrArg₂ Expr.smartAdd derivative_1250_10 derivative_1252_10).trans (by with_unfolding_all rfl)

theorem derivative_1254_10 : e1254.diff ⟨10, by decide⟩ = e14835 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1253_10) (congrArg (Expr.smartMul e1253) derivative_120_10)).trans (by with_unfolding_all rfl)

theorem derivative_1255_10 : e1255.diff ⟨10, by decide⟩ = e14836 := (congrArg₂ Expr.smartAdd derivative_1249_10 derivative_1254_10).trans (by with_unfolding_all rfl)

theorem derivative_1256_10 : e1256.diff ⟨10, by decide⟩ = e14837 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1255_10) (congrArg (Expr.smartMul e1255) derivative_73_10)).trans (by with_unfolding_all rfl)

theorem derivative_1257_10 : e1257.diff ⟨10, by decide⟩ = e14838 := (congrArg₂ Expr.smartAdd derivative_1247_10 derivative_1256_10).trans (by with_unfolding_all rfl)

theorem derivative_1258_10 : e1258.diff ⟨10, by decide⟩ = e14841 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1255_10) (congrArg (Expr.smartMul e1255) derivative_121_10)).trans (by with_unfolding_all rfl)

theorem derivative_1259_10 : e1259.diff ⟨10, by decide⟩ = e14842 := (congrArg₂ Expr.smartAdd derivative_1258_10 derivative_1258_10).trans (by with_unfolding_all rfl)

theorem derivative_1260_10 : e1260.diff ⟨10, by decide⟩ = e14845 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e250) derivative_1259_10) (congrArg (Expr.smartMul e1259) derivative_250_10)).trans (by with_unfolding_all rfl)

theorem derivative_1261_10 : e1261.diff ⟨10, by decide⟩ = e14848 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1260_10) (congrArg (Expr.smartMul e1260) derivative_248_10)).trans (by with_unfolding_all rfl)

theorem derivative_1262_10 : e1262.diff ⟨10, by decide⟩ = e14851 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1261_10) (congrArg (Expr.smartMul e1261) derivative_121_10)).trans (by with_unfolding_all rfl)

theorem derivative_1263_10 : e1263.diff ⟨10, by decide⟩ = e14854 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1255_10) (congrArg (Expr.smartMul e1255) derivative_147_10)).trans (by with_unfolding_all rfl)

theorem derivative_1264_10 : e1264.diff ⟨10, by decide⟩ = e14855 := (congrArg₂ Expr.smartAdd derivative_1262_10 derivative_1263_10).trans (by with_unfolding_all rfl)

theorem derivative_1265_10 : e1265.diff ⟨10, by decide⟩ = e14858 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1264_10) (congrArg (Expr.smartMul e1264) derivative_148_10)).trans (by with_unfolding_all rfl)

theorem derivative_1266_10 : e1266.diff ⟨10, by decide⟩ = e14859 := (congrArg₂ Expr.smartAdd derivative_1265_10 derivative_1265_10).trans (by with_unfolding_all rfl)

theorem derivative_1267_10 : e1267.diff ⟨10, by decide⟩ = e14860 := (congrArg Expr.smartNeg derivative_1266_10).trans (by with_unfolding_all rfl)

theorem derivative_1268_10 : e1268.diff ⟨10, by decide⟩ = e14863 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1267_10) (congrArg (Expr.smartMul e1267) derivative_245_10)).trans (by with_unfolding_all rfl)

theorem derivative_1269_10 : e1269.diff ⟨10, by decide⟩ = e14866 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1268_10) (congrArg (Expr.smartMul e1268) derivative_243_10)).trans (by with_unfolding_all rfl)

theorem derivative_1270_10 : e1270.diff ⟨10, by decide⟩ = e14869 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1269_10) (congrArg (Expr.smartMul e1269) derivative_183_10)).trans (by with_unfolding_all rfl)

theorem derivative_1271_10 : e1271.diff ⟨10, by decide⟩ = e14870 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1264_10) (congrArg (Expr.smartMul e1264) derivative_67_10)).trans (by with_unfolding_all rfl)

theorem derivative_1272_10 : e1272.diff ⟨10, by decide⟩ = e14873 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1271_10) (congrArg (Expr.smartMul e1271) derivative_184_10)).trans (by with_unfolding_all rfl)

theorem derivative_1273_10 : e1273.diff ⟨10, by decide⟩ = e14874 := (congrArg₂ Expr.smartAdd derivative_1270_10 derivative_1272_10).trans (by with_unfolding_all rfl)

theorem derivative_1274_10 : e1274.diff ⟨10, by decide⟩ = e14875 := (congrArg₂ Expr.smartAdd derivative_1257_10 derivative_1273_10).trans (by with_unfolding_all rfl)

theorem derivative_1275_10 : e1275.diff ⟨10, by decide⟩ = e14878 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1274_10) (congrArg (Expr.smartMul e1274) derivative_182_10)).trans (by with_unfolding_all rfl)

theorem derivative_1276_10 : e1276.diff ⟨10, by decide⟩ = e14879 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1268_10) (congrArg (Expr.smartMul e1268) derivative_158_10)).trans (by with_unfolding_all rfl)

theorem derivative_1277_10 : e1277.diff ⟨10, by decide⟩ = e14880 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1264_10) (congrArg (Expr.smartMul e1264) derivative_143_10)).trans (by with_unfolding_all rfl)

theorem derivative_1278_10 : e1278.diff ⟨10, by decide⟩ = e14881 := (congrArg Expr.smartNeg derivative_1277_10).trans (by with_unfolding_all rfl)

theorem derivative_1279_10 : e1279.diff ⟨10, by decide⟩ = e14882 := (congrArg₂ Expr.smartAdd derivative_1276_10 derivative_1278_10).trans (by with_unfolding_all rfl)

theorem derivative_1280_10 : e1280.diff ⟨10, by decide⟩ = e14885 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1279_10) (congrArg (Expr.smartMul e1279) derivative_168_10)).trans (by with_unfolding_all rfl)

theorem derivative_1281_10 : e1281.diff ⟨10, by decide⟩ = e14886 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1264_10) (congrArg (Expr.smartMul e1264) derivative_158_10)).trans (by with_unfolding_all rfl)

theorem derivative_1282_10 : e1282.diff ⟨10, by decide⟩ = e14887 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1268_10) (congrArg (Expr.smartMul e1268) derivative_143_10)).trans (by with_unfolding_all rfl)

theorem derivative_1283_10 : e1283.diff ⟨10, by decide⟩ = e14888 := (congrArg₂ Expr.smartAdd derivative_1281_10 derivative_1282_10).trans (by with_unfolding_all rfl)

theorem derivative_1284_10 : e1284.diff ⟨10, by decide⟩ = e14891 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1283_10) (congrArg (Expr.smartMul e1283) derivative_161_10)).trans (by with_unfolding_all rfl)

theorem derivative_1285_10 : e1285.diff ⟨10, by decide⟩ = e14892 := (congrArg₂ Expr.smartAdd derivative_1284_10 derivative_1284_10).trans (by with_unfolding_all rfl)

theorem derivative_1286_10 : e1286.diff ⟨10, by decide⟩ = e14893 := (congrArg Expr.smartNeg derivative_1285_10).trans (by with_unfolding_all rfl)

theorem derivative_1287_10 : e1287.diff ⟨10, by decide⟩ = e14896 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1286_10) (congrArg (Expr.smartMul e1286) derivative_260_10)).trans (by with_unfolding_all rfl)

theorem derivative_1288_10 : e1288.diff ⟨10, by decide⟩ = e14897 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1287_10) (congrArg (Expr.smartMul e1287) derivative_158_10)).trans (by with_unfolding_all rfl)

theorem derivative_1289_10 : e1289.diff ⟨10, by decide⟩ = e14898 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1283_10) (congrArg (Expr.smartMul e1283) derivative_143_10)).trans (by with_unfolding_all rfl)

theorem derivative_1290_10 : e1290.diff ⟨10, by decide⟩ = e14899 := (congrArg₂ Expr.smartAdd derivative_1288_10 derivative_1289_10).trans (by with_unfolding_all rfl)

theorem derivative_1291_10 : e1291.diff ⟨10, by decide⟩ = e14902 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1290_10) (congrArg (Expr.smartMul e1290) derivative_172_10)).trans (by with_unfolding_all rfl)

theorem derivative_1292_10 : e1292.diff ⟨10, by decide⟩ = e14903 := (congrArg₂ Expr.smartAdd derivative_1280_10 derivative_1291_10).trans (by with_unfolding_all rfl)

theorem derivative_1293_10 : e1293.diff ⟨10, by decide⟩ = e14906 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1292_10) (congrArg (Expr.smartMul e1292) derivative_253_10)).trans (by with_unfolding_all rfl)

theorem derivative_1294_10 : e1294.diff ⟨10, by decide⟩ = e14909 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1293_10) (congrArg (Expr.smartMul e1293) derivative_179_10)).trans (by with_unfolding_all rfl)

theorem derivative_1295_10 : e1295.diff ⟨10, by decide⟩ = e14912 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1287_10) (congrArg (Expr.smartMul e1287) derivative_154_10)).trans (by with_unfolding_all rfl)

theorem derivative_1296_10 : e1296.diff ⟨10, by decide⟩ = e14915 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1268_10) (congrArg (Expr.smartMul e1268) derivative_165_10)).trans (by with_unfolding_all rfl)

theorem derivative_1297_10 : e1297.diff ⟨10, by decide⟩ = e14916 := (congrArg₂ Expr.smartAdd derivative_1295_10 derivative_1296_10).trans (by with_unfolding_all rfl)

theorem derivative_1298_10 : e1298.diff ⟨10, by decide⟩ = e14919 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1297_10) (congrArg (Expr.smartMul e1297) derivative_181_10)).trans (by with_unfolding_all rfl)

theorem derivative_1299_10 : e1299.diff ⟨10, by decide⟩ = e14920 := (congrArg₂ Expr.smartAdd derivative_1294_10 derivative_1298_10).trans (by with_unfolding_all rfl)

theorem derivative_1300_10 : e1300.diff ⟨10, by decide⟩ = e14923 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1299_10) (congrArg (Expr.smartMul e1299) derivative_186_10)).trans (by with_unfolding_all rfl)

theorem derivative_1301_10 : e1301.diff ⟨10, by decide⟩ = e14924 := (congrArg₂ Expr.smartAdd derivative_1275_10 derivative_1300_10).trans (by with_unfolding_all rfl)

theorem derivative_1302_10 : e1302.diff ⟨10, by decide⟩ = e14927 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1290_10) (congrArg (Expr.smartMul e1290) derivative_263_10)).trans (by with_unfolding_all rfl)

theorem derivative_1303_10 : e1303.diff ⟨10, by decide⟩ = e14930 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1302_10) (congrArg (Expr.smartMul e1302) derivative_176_10)).trans (by with_unfolding_all rfl)

theorem derivative_1304_10 : e1304.diff ⟨10, by decide⟩ = e14931 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1283_10) (congrArg (Expr.smartMul e1283) derivative_158_10)).trans (by with_unfolding_all rfl)

theorem derivative_1305_10 : e1305.diff ⟨10, by decide⟩ = e14932 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1287_10) (congrArg (Expr.smartMul e1287) derivative_143_10)).trans (by with_unfolding_all rfl)

theorem derivative_1306_10 : e1306.diff ⟨10, by decide⟩ = e14933 := (congrArg Expr.smartNeg derivative_1305_10).trans (by with_unfolding_all rfl)

theorem derivative_1307_10 : e1307.diff ⟨10, by decide⟩ = e14934 := (congrArg₂ Expr.smartAdd derivative_1304_10 derivative_1306_10).trans (by with_unfolding_all rfl)

theorem derivative_1308_10 : e1308.diff ⟨10, by decide⟩ = e14937 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1307_10) (congrArg (Expr.smartMul e1307) derivative_177_10)).trans (by with_unfolding_all rfl)

theorem derivative_1309_10 : e1309.diff ⟨10, by decide⟩ = e14938 := (congrArg₂ Expr.smartAdd derivative_1303_10 derivative_1308_10).trans (by with_unfolding_all rfl)

theorem derivative_1310_10 : e1310.diff ⟨10, by decide⟩ = e14939 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1309_10) (congrArg (Expr.smartMul e1309) derivative_188_10)).trans (by with_unfolding_all rfl)

theorem derivative_1311_10 : e1311.diff ⟨10, by decide⟩ = e14940 := (congrArg₂ Expr.smartAdd derivative_1301_10 derivative_1310_10).trans (by with_unfolding_all rfl)

theorem derivative_194_11 : e194.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_11).trans (by with_unfolding_all rfl)

theorem derivative_1143_11 : e1143.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_11) (congrArg (Expr.smartMul e2) derivative_194_11)).trans (by with_unfolding_all rfl)

theorem derivative_191_11 : e191.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_11) (congrArg (Expr.smartMul e6) derivative_6_11)).trans (by with_unfolding_all rfl)

theorem derivative_192_11 : e192.diff ⟨11, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_11).trans (by with_unfolding_all rfl)

theorem derivative_193_11 : e193.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_11).trans (by with_unfolding_all rfl)

theorem derivative_1144_11 : e1144.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1143_11) (congrArg (Expr.smartMul e1143) derivative_193_11)).trans (by with_unfolding_all rfl)

theorem derivative_1145_11 : e1145.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1144_11) (congrArg (Expr.smartMul e1144) derivative_5_11)).trans (by with_unfolding_all rfl)

theorem derivative_1146_11 : e1146.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_11) (congrArg (Expr.smartMul e2) derivative_6_11)).trans (by with_unfolding_all rfl)

theorem derivative_1147_11 : e1147.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1146_11) (congrArg (Expr.smartMul e1146) derivative_7_11)).trans (by with_unfolding_all rfl)

theorem derivative_1148_11 : e1148.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1145_11 derivative_1147_11).trans (by with_unfolding_all rfl)

theorem derivative_1149_11 : e1149.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1148_11) (congrArg (Expr.smartMul e1148) derivative_10_11)).trans (by with_unfolding_all rfl)

theorem derivative_1150_11 : e1150.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1148_11) (congrArg (Expr.smartMul e1148) derivative_8_11)).trans (by with_unfolding_all rfl)

theorem derivative_1151_11 : e1151.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1150_11 derivative_1150_11).trans (by with_unfolding_all rfl)

theorem derivative_203_11 : e203.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_11) (congrArg (Expr.smartMul e30) derivative_13_11)).trans (by with_unfolding_all rfl)

theorem derivative_204_11 : e204.diff ⟨11, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_11).trans (by with_unfolding_all rfl)

theorem derivative_1152_11 : e1152.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1151_11) (congrArg (Expr.smartMul e1151) derivative_204_11)).trans (by with_unfolding_all rfl)

theorem derivative_200_11 : e200.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_11) (congrArg (Expr.smartMul e30) derivative_30_11)).trans (by with_unfolding_all rfl)

theorem derivative_201_11 : e201.diff ⟨11, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_11).trans (by with_unfolding_all rfl)

theorem derivative_202_11 : e202.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_11).trans (by with_unfolding_all rfl)

theorem derivative_1153_11 : e1153.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1152_11) (congrArg (Expr.smartMul e1152) derivative_202_11)).trans (by with_unfolding_all rfl)

theorem derivative_1154_11 : e1154.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1153_11) (congrArg (Expr.smartMul e1153) derivative_8_11)).trans (by with_unfolding_all rfl)

theorem derivative_1155_11 : e1155.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1148_11) (congrArg (Expr.smartMul e1148) derivative_31_11)).trans (by with_unfolding_all rfl)

theorem derivative_1156_11 : e1156.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_11 derivative_1155_11).trans (by with_unfolding_all rfl)

theorem derivative_1157_11 : e1157.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1156_11) (congrArg (Expr.smartMul e1156) derivative_32_11)).trans (by with_unfolding_all rfl)

theorem derivative_1158_11 : e1158.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1157_11 derivative_1157_11).trans (by with_unfolding_all rfl)

theorem derivative_1159_11 : e1159.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1158_11).trans (by with_unfolding_all rfl)

theorem derivative_1160_11 : e1160.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1159_11) (congrArg (Expr.smartMul e1159) derivative_199_11)).trans (by with_unfolding_all rfl)

theorem derivative_1161_11 : e1161.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1160_11) (congrArg (Expr.smartMul e1160) derivative_197_11)).trans (by with_unfolding_all rfl)

theorem derivative_1162_11 : e1162.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1161_11) (congrArg (Expr.smartMul e1161) derivative_68_11)).trans (by with_unfolding_all rfl)

theorem derivative_1163_11 : e1163.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1156_11) (congrArg (Expr.smartMul e1156) derivative_67_11)).trans (by with_unfolding_all rfl)

theorem derivative_1164_11 : e1164.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1163_11) (congrArg (Expr.smartMul e1163) derivative_69_11)).trans (by with_unfolding_all rfl)

theorem derivative_1165_11 : e1165.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1162_11 derivative_1164_11).trans (by with_unfolding_all rfl)

theorem derivative_1166_11 : e1166.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1149_11 derivative_1165_11).trans (by with_unfolding_all rfl)

theorem derivative_1167_11 : e1167.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1166_11) (congrArg (Expr.smartMul e1166) derivative_66_11)).trans (by with_unfolding_all rfl)

theorem derivative_1168_11 : e1168.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1160_11) (congrArg (Expr.smartMul e1160) derivative_42_11)).trans (by with_unfolding_all rfl)

theorem derivative_1169_11 : e1169.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1156_11) (congrArg (Expr.smartMul e1156) derivative_26_11)).trans (by with_unfolding_all rfl)

theorem derivative_1170_11 : e1170.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1169_11).trans (by with_unfolding_all rfl)

theorem derivative_1171_11 : e1171.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1168_11 derivative_1170_11).trans (by with_unfolding_all rfl)

theorem derivative_1172_11 : e1172.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1171_11) (congrArg (Expr.smartMul e1171) derivative_52_11)).trans (by with_unfolding_all rfl)

theorem derivative_1173_11 : e1173.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1156_11) (congrArg (Expr.smartMul e1156) derivative_42_11)).trans (by with_unfolding_all rfl)

theorem derivative_1174_11 : e1174.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1160_11) (congrArg (Expr.smartMul e1160) derivative_26_11)).trans (by with_unfolding_all rfl)

theorem derivative_1175_11 : e1175.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_11 derivative_1174_11).trans (by with_unfolding_all rfl)

theorem derivative_1176_11 : e1176.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1175_11) (congrArg (Expr.smartMul e1175) derivative_45_11)).trans (by with_unfolding_all rfl)

theorem derivative_1177_11 : e1177.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1176_11 derivative_1176_11).trans (by with_unfolding_all rfl)

theorem derivative_1178_11 : e1178.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1177_11).trans (by with_unfolding_all rfl)

theorem derivative_1179_11 : e1179.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e214) derivative_1178_11) (congrArg (Expr.smartMul e1178) derivative_214_11)).trans (by with_unfolding_all rfl)

theorem derivative_1180_11 : e1180.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1179_11) (congrArg (Expr.smartMul e1179) derivative_42_11)).trans (by with_unfolding_all rfl)

theorem derivative_1181_11 : e1181.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1175_11) (congrArg (Expr.smartMul e1175) derivative_26_11)).trans (by with_unfolding_all rfl)

theorem derivative_1182_11 : e1182.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1180_11 derivative_1181_11).trans (by with_unfolding_all rfl)

theorem derivative_1183_11 : e1183.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1182_11) (congrArg (Expr.smartMul e1182) derivative_56_11)).trans (by with_unfolding_all rfl)

theorem derivative_1184_11 : e1184.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1172_11 derivative_1183_11).trans (by with_unfolding_all rfl)

theorem derivative_1185_11 : e1185.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1184_11) (congrArg (Expr.smartMul e1184) derivative_207_11)).trans (by with_unfolding_all rfl)

theorem derivative_1186_11 : e1186.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1185_11) (congrArg (Expr.smartMul e1185) derivative_63_11)).trans (by with_unfolding_all rfl)

theorem derivative_1187_11 : e1187.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1179_11) (congrArg (Expr.smartMul e1179) derivative_38_11)).trans (by with_unfolding_all rfl)

theorem derivative_1188_11 : e1188.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1160_11) (congrArg (Expr.smartMul e1160) derivative_49_11)).trans (by with_unfolding_all rfl)

theorem derivative_1189_11 : e1189.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1187_11 derivative_1188_11).trans (by with_unfolding_all rfl)

theorem derivative_1190_11 : e1190.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1189_11) (congrArg (Expr.smartMul e1189) derivative_65_11)).trans (by with_unfolding_all rfl)

theorem derivative_1191_11 : e1191.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1186_11 derivative_1190_11).trans (by with_unfolding_all rfl)

theorem derivative_1192_11 : e1192.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1191_11) (congrArg (Expr.smartMul e1191) derivative_71_11)).trans (by with_unfolding_all rfl)

theorem derivative_1193_11 : e1193.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1167_11 derivative_1192_11).trans (by with_unfolding_all rfl)

theorem derivative_1194_11 : e1194.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e217) derivative_1182_11) (congrArg (Expr.smartMul e1182) derivative_217_11)).trans (by with_unfolding_all rfl)

theorem derivative_1195_11 : e1195.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1194_11) (congrArg (Expr.smartMul e1194) derivative_60_11)).trans (by with_unfolding_all rfl)

theorem derivative_1196_11 : e1196.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1175_11) (congrArg (Expr.smartMul e1175) derivative_42_11)).trans (by with_unfolding_all rfl)

theorem derivative_1197_11 : e1197.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1179_11) (congrArg (Expr.smartMul e1179) derivative_26_11)).trans (by with_unfolding_all rfl)

theorem derivative_1198_11 : e1198.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1197_11).trans (by with_unfolding_all rfl)

theorem derivative_1199_11 : e1199.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1196_11 derivative_1198_11).trans (by with_unfolding_all rfl)

theorem derivative_1200_11 : e1200.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1199_11) (congrArg (Expr.smartMul e1199) derivative_61_11)).trans (by with_unfolding_all rfl)

theorem derivative_1201_11 : e1201.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1195_11 derivative_1200_11).trans (by with_unfolding_all rfl)

theorem derivative_1202_11 : e1202.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1201_11) (congrArg (Expr.smartMul e1201) derivative_73_11)).trans (by with_unfolding_all rfl)

theorem derivative_1203_11 : e1203.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_11 derivative_1202_11).trans (by with_unfolding_all rfl)

theorem derivative_1204_11 : e1204.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1201_11) (congrArg (Expr.smartMul e1201) derivative_62_11)).trans (by with_unfolding_all rfl)

theorem derivative_1205_11 : e1205.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1204_11 derivative_1204_11).trans (by with_unfolding_all rfl)

theorem derivative_1206_11 : e1206.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1205_11) (congrArg (Expr.smartMul e1205) derivative_227_11)).trans (by with_unfolding_all rfl)

theorem derivative_1207_11 : e1207.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e225) derivative_1206_11) (congrArg (Expr.smartMul e1206) derivative_225_11)).trans (by with_unfolding_all rfl)

theorem derivative_1208_11 : e1208.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1207_11) (congrArg (Expr.smartMul e1207) derivative_62_11)).trans (by with_unfolding_all rfl)

theorem derivative_1209_11 : e1209.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1201_11) (congrArg (Expr.smartMul e1201) derivative_90_11)).trans (by with_unfolding_all rfl)

theorem derivative_1210_11 : e1210.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_11 derivative_1209_11).trans (by with_unfolding_all rfl)

theorem derivative_1211_11 : e1211.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1210_11) (congrArg (Expr.smartMul e1210) derivative_91_11)).trans (by with_unfolding_all rfl)

theorem derivative_1212_11 : e1212.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1211_11 derivative_1211_11).trans (by with_unfolding_all rfl)

theorem derivative_1213_11 : e1213.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1212_11).trans (by with_unfolding_all rfl)

theorem derivative_1214_11 : e1214.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e222) derivative_1213_11) (congrArg (Expr.smartMul e1213) derivative_222_11)).trans (by with_unfolding_all rfl)

theorem derivative_1215_11 : e1215.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e220) derivative_1214_11) (congrArg (Expr.smartMul e1214) derivative_220_11)).trans (by with_unfolding_all rfl)

theorem derivative_1216_11 : e1216.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1215_11) (congrArg (Expr.smartMul e1215) derivative_126_11)).trans (by with_unfolding_all rfl)

theorem derivative_1217_11 : e1217.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1210_11) (congrArg (Expr.smartMul e1210) derivative_67_11)).trans (by with_unfolding_all rfl)

theorem derivative_1218_11 : e1218.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1217_11) (congrArg (Expr.smartMul e1217) derivative_127_11)).trans (by with_unfolding_all rfl)

theorem derivative_1219_11 : e1219.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1216_11 derivative_1218_11).trans (by with_unfolding_all rfl)

theorem derivative_1220_11 : e1220.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1203_11 derivative_1219_11).trans (by with_unfolding_all rfl)

theorem derivative_1221_11 : e1221.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1220_11) (congrArg (Expr.smartMul e1220) derivative_125_11)).trans (by with_unfolding_all rfl)

theorem derivative_1222_11 : e1222.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1214_11) (congrArg (Expr.smartMul e1214) derivative_101_11)).trans (by with_unfolding_all rfl)

theorem derivative_1223_11 : e1223.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1210_11) (congrArg (Expr.smartMul e1210) derivative_86_11)).trans (by with_unfolding_all rfl)

theorem derivative_1224_11 : e1224.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1223_11).trans (by with_unfolding_all rfl)

theorem derivative_1225_11 : e1225.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1222_11 derivative_1224_11).trans (by with_unfolding_all rfl)

theorem derivative_1226_11 : e1226.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1225_11) (congrArg (Expr.smartMul e1225) derivative_111_11)).trans (by with_unfolding_all rfl)

theorem derivative_1227_11 : e1227.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1210_11) (congrArg (Expr.smartMul e1210) derivative_101_11)).trans (by with_unfolding_all rfl)

theorem derivative_1228_11 : e1228.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1214_11) (congrArg (Expr.smartMul e1214) derivative_86_11)).trans (by with_unfolding_all rfl)

theorem derivative_1229_11 : e1229.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_11 derivative_1228_11).trans (by with_unfolding_all rfl)

theorem derivative_1230_11 : e1230.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1229_11) (congrArg (Expr.smartMul e1229) derivative_104_11)).trans (by with_unfolding_all rfl)

theorem derivative_1231_11 : e1231.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1230_11 derivative_1230_11).trans (by with_unfolding_all rfl)

theorem derivative_1232_11 : e1232.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1231_11).trans (by with_unfolding_all rfl)

theorem derivative_1233_11 : e1233.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e237) derivative_1232_11) (congrArg (Expr.smartMul e1232) derivative_237_11)).trans (by with_unfolding_all rfl)

theorem derivative_1234_11 : e1234.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1233_11) (congrArg (Expr.smartMul e1233) derivative_101_11)).trans (by with_unfolding_all rfl)

theorem derivative_1235_11 : e1235.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1229_11) (congrArg (Expr.smartMul e1229) derivative_86_11)).trans (by with_unfolding_all rfl)

theorem derivative_1236_11 : e1236.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1234_11 derivative_1235_11).trans (by with_unfolding_all rfl)

theorem derivative_1237_11 : e1237.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1236_11) (congrArg (Expr.smartMul e1236) derivative_115_11)).trans (by with_unfolding_all rfl)

theorem derivative_1238_11 : e1238.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1226_11 derivative_1237_11).trans (by with_unfolding_all rfl)

theorem derivative_1239_11 : e1239.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e230) derivative_1238_11) (congrArg (Expr.smartMul e1238) derivative_230_11)).trans (by with_unfolding_all rfl)

theorem derivative_1240_11 : e1240.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1239_11) (congrArg (Expr.smartMul e1239) derivative_122_11)).trans (by with_unfolding_all rfl)

theorem derivative_1241_11 : e1241.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1233_11) (congrArg (Expr.smartMul e1233) derivative_97_11)).trans (by with_unfolding_all rfl)

theorem derivative_1242_11 : e1242.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1214_11) (congrArg (Expr.smartMul e1214) derivative_108_11)).trans (by with_unfolding_all rfl)

theorem derivative_1243_11 : e1243.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1241_11 derivative_1242_11).trans (by with_unfolding_all rfl)

theorem derivative_1244_11 : e1244.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1243_11) (congrArg (Expr.smartMul e1243) derivative_124_11)).trans (by with_unfolding_all rfl)

theorem derivative_1245_11 : e1245.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1240_11 derivative_1244_11).trans (by with_unfolding_all rfl)

theorem derivative_1246_11 : e1246.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1245_11) (congrArg (Expr.smartMul e1245) derivative_129_11)).trans (by with_unfolding_all rfl)

theorem derivative_1247_11 : e1247.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1221_11 derivative_1246_11).trans (by with_unfolding_all rfl)

theorem derivative_1248_11 : e1248.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e240) derivative_1236_11) (congrArg (Expr.smartMul e1236) derivative_240_11)).trans (by with_unfolding_all rfl)

theorem derivative_1249_11 : e1249.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1248_11) (congrArg (Expr.smartMul e1248) derivative_119_11)).trans (by with_unfolding_all rfl)

theorem derivative_1250_11 : e1250.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1229_11) (congrArg (Expr.smartMul e1229) derivative_101_11)).trans (by with_unfolding_all rfl)

theorem derivative_1251_11 : e1251.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1233_11) (congrArg (Expr.smartMul e1233) derivative_86_11)).trans (by with_unfolding_all rfl)

theorem derivative_1252_11 : e1252.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1251_11).trans (by with_unfolding_all rfl)

theorem derivative_1253_11 : e1253.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1250_11 derivative_1252_11).trans (by with_unfolding_all rfl)

theorem derivative_1254_11 : e1254.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1253_11) (congrArg (Expr.smartMul e1253) derivative_120_11)).trans (by with_unfolding_all rfl)

theorem derivative_1255_11 : e1255.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1249_11 derivative_1254_11).trans (by with_unfolding_all rfl)

theorem derivative_1256_11 : e1256.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1255_11) (congrArg (Expr.smartMul e1255) derivative_73_11)).trans (by with_unfolding_all rfl)

theorem derivative_1257_11 : e1257.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_11 derivative_1256_11).trans (by with_unfolding_all rfl)

theorem derivative_1258_11 : e1258.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1255_11) (congrArg (Expr.smartMul e1255) derivative_121_11)).trans (by with_unfolding_all rfl)

theorem derivative_1259_11 : e1259.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1258_11 derivative_1258_11).trans (by with_unfolding_all rfl)

theorem derivative_1260_11 : e1260.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e250) derivative_1259_11) (congrArg (Expr.smartMul e1259) derivative_250_11)).trans (by with_unfolding_all rfl)

theorem derivative_1261_11 : e1261.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1260_11) (congrArg (Expr.smartMul e1260) derivative_248_11)).trans (by with_unfolding_all rfl)

theorem derivative_1262_11 : e1262.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1261_11) (congrArg (Expr.smartMul e1261) derivative_121_11)).trans (by with_unfolding_all rfl)

theorem derivative_1263_11 : e1263.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1255_11) (congrArg (Expr.smartMul e1255) derivative_147_11)).trans (by with_unfolding_all rfl)

theorem derivative_1264_11 : e1264.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_11 derivative_1263_11).trans (by with_unfolding_all rfl)

theorem derivative_1265_11 : e1265.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1264_11) (congrArg (Expr.smartMul e1264) derivative_148_11)).trans (by with_unfolding_all rfl)

theorem derivative_1266_11 : e1266.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1265_11 derivative_1265_11).trans (by with_unfolding_all rfl)

theorem derivative_1267_11 : e1267.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1266_11).trans (by with_unfolding_all rfl)

theorem derivative_1268_11 : e1268.diff ⟨11, by decide⟩ = e14941 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1267_11) (congrArg (Expr.smartMul e1267) derivative_245_11)).trans (by with_unfolding_all rfl)

theorem derivative_1269_11 : e1269.diff ⟨11, by decide⟩ = e14944 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1268_11) (congrArg (Expr.smartMul e1268) derivative_243_11)).trans (by with_unfolding_all rfl)

theorem derivative_1270_11 : e1270.diff ⟨11, by decide⟩ = e14945 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1269_11) (congrArg (Expr.smartMul e1269) derivative_183_11)).trans (by with_unfolding_all rfl)

theorem derivative_1271_11 : e1271.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1264_11) (congrArg (Expr.smartMul e1264) derivative_67_11)).trans (by with_unfolding_all rfl)

theorem derivative_1272_11 : e1272.diff ⟨11, by decide⟩ = e14946 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1271_11) (congrArg (Expr.smartMul e1271) derivative_184_11)).trans (by with_unfolding_all rfl)

theorem derivative_1273_11 : e1273.diff ⟨11, by decide⟩ = e14947 := (congrArg₂ Expr.smartAdd derivative_1270_11 derivative_1272_11).trans (by with_unfolding_all rfl)

theorem derivative_1274_11 : e1274.diff ⟨11, by decide⟩ = e14947 := (congrArg₂ Expr.smartAdd derivative_1257_11 derivative_1273_11).trans (by with_unfolding_all rfl)

theorem derivative_1275_11 : e1275.diff ⟨11, by decide⟩ = e14950 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1274_11) (congrArg (Expr.smartMul e1274) derivative_182_11)).trans (by with_unfolding_all rfl)

theorem derivative_1276_11 : e1276.diff ⟨11, by decide⟩ = e14951 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1268_11) (congrArg (Expr.smartMul e1268) derivative_158_11)).trans (by with_unfolding_all rfl)

theorem derivative_1277_11 : e1277.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1264_11) (congrArg (Expr.smartMul e1264) derivative_143_11)).trans (by with_unfolding_all rfl)

theorem derivative_1278_11 : e1278.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1277_11).trans (by with_unfolding_all rfl)

theorem derivative_1279_11 : e1279.diff ⟨11, by decide⟩ = e14951 := (congrArg₂ Expr.smartAdd derivative_1276_11 derivative_1278_11).trans (by with_unfolding_all rfl)

theorem derivative_1280_11 : e1280.diff ⟨11, by decide⟩ = e14954 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1279_11) (congrArg (Expr.smartMul e1279) derivative_168_11)).trans (by with_unfolding_all rfl)

theorem derivative_1281_11 : e1281.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1264_11) (congrArg (Expr.smartMul e1264) derivative_158_11)).trans (by with_unfolding_all rfl)

theorem derivative_1282_11 : e1282.diff ⟨11, by decide⟩ = e14955 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1268_11) (congrArg (Expr.smartMul e1268) derivative_143_11)).trans (by with_unfolding_all rfl)

theorem derivative_1283_11 : e1283.diff ⟨11, by decide⟩ = e14955 := (congrArg₂ Expr.smartAdd derivative_1281_11 derivative_1282_11).trans (by with_unfolding_all rfl)

theorem derivative_1284_11 : e1284.diff ⟨11, by decide⟩ = e14958 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1283_11) (congrArg (Expr.smartMul e1283) derivative_161_11)).trans (by with_unfolding_all rfl)

theorem derivative_1285_11 : e1285.diff ⟨11, by decide⟩ = e14959 := (congrArg₂ Expr.smartAdd derivative_1284_11 derivative_1284_11).trans (by with_unfolding_all rfl)

theorem derivative_1286_11 : e1286.diff ⟨11, by decide⟩ = e14960 := (congrArg Expr.smartNeg derivative_1285_11).trans (by with_unfolding_all rfl)

theorem derivative_1287_11 : e1287.diff ⟨11, by decide⟩ = e14963 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1286_11) (congrArg (Expr.smartMul e1286) derivative_260_11)).trans (by with_unfolding_all rfl)

theorem derivative_1288_11 : e1288.diff ⟨11, by decide⟩ = e14964 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1287_11) (congrArg (Expr.smartMul e1287) derivative_158_11)).trans (by with_unfolding_all rfl)

theorem derivative_1289_11 : e1289.diff ⟨11, by decide⟩ = e14965 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1283_11) (congrArg (Expr.smartMul e1283) derivative_143_11)).trans (by with_unfolding_all rfl)

theorem derivative_1290_11 : e1290.diff ⟨11, by decide⟩ = e14966 := (congrArg₂ Expr.smartAdd derivative_1288_11 derivative_1289_11).trans (by with_unfolding_all rfl)

theorem derivative_1291_11 : e1291.diff ⟨11, by decide⟩ = e14969 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1290_11) (congrArg (Expr.smartMul e1290) derivative_172_11)).trans (by with_unfolding_all rfl)

theorem derivative_1292_11 : e1292.diff ⟨11, by decide⟩ = e14970 := (congrArg₂ Expr.smartAdd derivative_1280_11 derivative_1291_11).trans (by with_unfolding_all rfl)

theorem derivative_1293_11 : e1293.diff ⟨11, by decide⟩ = e14973 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1292_11) (congrArg (Expr.smartMul e1292) derivative_253_11)).trans (by with_unfolding_all rfl)

theorem derivative_1294_11 : e1294.diff ⟨11, by decide⟩ = e14976 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1293_11) (congrArg (Expr.smartMul e1293) derivative_179_11)).trans (by with_unfolding_all rfl)

theorem derivative_1295_11 : e1295.diff ⟨11, by decide⟩ = e14979 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1287_11) (congrArg (Expr.smartMul e1287) derivative_154_11)).trans (by with_unfolding_all rfl)

theorem derivative_1296_11 : e1296.diff ⟨11, by decide⟩ = e14982 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1268_11) (congrArg (Expr.smartMul e1268) derivative_165_11)).trans (by with_unfolding_all rfl)

theorem derivative_1297_11 : e1297.diff ⟨11, by decide⟩ = e14983 := (congrArg₂ Expr.smartAdd derivative_1295_11 derivative_1296_11).trans (by with_unfolding_all rfl)

theorem derivative_1298_11 : e1298.diff ⟨11, by decide⟩ = e14986 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1297_11) (congrArg (Expr.smartMul e1297) derivative_181_11)).trans (by with_unfolding_all rfl)

theorem derivative_1299_11 : e1299.diff ⟨11, by decide⟩ = e14987 := (congrArg₂ Expr.smartAdd derivative_1294_11 derivative_1298_11).trans (by with_unfolding_all rfl)

theorem derivative_1300_11 : e1300.diff ⟨11, by decide⟩ = e14990 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1299_11) (congrArg (Expr.smartMul e1299) derivative_186_11)).trans (by with_unfolding_all rfl)

theorem derivative_1301_11 : e1301.diff ⟨11, by decide⟩ = e14991 := (congrArg₂ Expr.smartAdd derivative_1275_11 derivative_1300_11).trans (by with_unfolding_all rfl)

theorem derivative_1302_11 : e1302.diff ⟨11, by decide⟩ = e14994 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1290_11) (congrArg (Expr.smartMul e1290) derivative_263_11)).trans (by with_unfolding_all rfl)

theorem derivative_1303_11 : e1303.diff ⟨11, by decide⟩ = e14997 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1302_11) (congrArg (Expr.smartMul e1302) derivative_176_11)).trans (by with_unfolding_all rfl)

theorem derivative_1304_11 : e1304.diff ⟨11, by decide⟩ = e14998 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1283_11) (congrArg (Expr.smartMul e1283) derivative_158_11)).trans (by with_unfolding_all rfl)

theorem derivative_1305_11 : e1305.diff ⟨11, by decide⟩ = e14999 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1287_11) (congrArg (Expr.smartMul e1287) derivative_143_11)).trans (by with_unfolding_all rfl)

theorem derivative_1306_11 : e1306.diff ⟨11, by decide⟩ = e15000 := (congrArg Expr.smartNeg derivative_1305_11).trans (by with_unfolding_all rfl)

theorem derivative_1307_11 : e1307.diff ⟨11, by decide⟩ = e15001 := (congrArg₂ Expr.smartAdd derivative_1304_11 derivative_1306_11).trans (by with_unfolding_all rfl)

theorem derivative_1308_11 : e1308.diff ⟨11, by decide⟩ = e15004 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1307_11) (congrArg (Expr.smartMul e1307) derivative_177_11)).trans (by with_unfolding_all rfl)

theorem derivative_1309_11 : e1309.diff ⟨11, by decide⟩ = e15005 := (congrArg₂ Expr.smartAdd derivative_1303_11 derivative_1308_11).trans (by with_unfolding_all rfl)

theorem derivative_1310_11 : e1310.diff ⟨11, by decide⟩ = e15006 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1309_11) (congrArg (Expr.smartMul e1309) derivative_188_11)).trans (by with_unfolding_all rfl)

theorem derivative_1311_11 : e1311.diff ⟨11, by decide⟩ = e15007 := (congrArg₂ Expr.smartAdd derivative_1301_11 derivative_1310_11).trans (by with_unfolding_all rfl)

theorem derivative_194_12 : e194.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_12).trans (by with_unfolding_all rfl)

theorem derivative_1143_12 : e1143.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_12) (congrArg (Expr.smartMul e2) derivative_194_12)).trans (by with_unfolding_all rfl)

theorem derivative_191_12 : e191.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_12) (congrArg (Expr.smartMul e6) derivative_6_12)).trans (by with_unfolding_all rfl)

theorem derivative_192_12 : e192.diff ⟨12, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_12).trans (by with_unfolding_all rfl)

theorem derivative_193_12 : e193.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_12).trans (by with_unfolding_all rfl)

theorem derivative_1144_12 : e1144.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1143_12) (congrArg (Expr.smartMul e1143) derivative_193_12)).trans (by with_unfolding_all rfl)

theorem derivative_1145_12 : e1145.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1144_12) (congrArg (Expr.smartMul e1144) derivative_5_12)).trans (by with_unfolding_all rfl)

theorem derivative_1146_12 : e1146.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_12) (congrArg (Expr.smartMul e2) derivative_6_12)).trans (by with_unfolding_all rfl)

theorem derivative_1147_12 : e1147.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1146_12) (congrArg (Expr.smartMul e1146) derivative_7_12)).trans (by with_unfolding_all rfl)

theorem derivative_1148_12 : e1148.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1145_12 derivative_1147_12).trans (by with_unfolding_all rfl)

theorem derivative_1149_12 : e1149.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1148_12) (congrArg (Expr.smartMul e1148) derivative_10_12)).trans (by with_unfolding_all rfl)

theorem derivative_1150_12 : e1150.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1148_12) (congrArg (Expr.smartMul e1148) derivative_8_12)).trans (by with_unfolding_all rfl)

theorem derivative_1151_12 : e1151.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1150_12 derivative_1150_12).trans (by with_unfolding_all rfl)

theorem derivative_203_12 : e203.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_12) (congrArg (Expr.smartMul e30) derivative_13_12)).trans (by with_unfolding_all rfl)

theorem derivative_204_12 : e204.diff ⟨12, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_12).trans (by with_unfolding_all rfl)

theorem derivative_1152_12 : e1152.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1151_12) (congrArg (Expr.smartMul e1151) derivative_204_12)).trans (by with_unfolding_all rfl)

theorem derivative_200_12 : e200.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_12) (congrArg (Expr.smartMul e30) derivative_30_12)).trans (by with_unfolding_all rfl)

theorem derivative_201_12 : e201.diff ⟨12, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_12).trans (by with_unfolding_all rfl)

theorem derivative_202_12 : e202.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_12).trans (by with_unfolding_all rfl)

theorem derivative_1153_12 : e1153.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1152_12) (congrArg (Expr.smartMul e1152) derivative_202_12)).trans (by with_unfolding_all rfl)

theorem derivative_1154_12 : e1154.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1153_12) (congrArg (Expr.smartMul e1153) derivative_8_12)).trans (by with_unfolding_all rfl)

theorem derivative_1155_12 : e1155.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1148_12) (congrArg (Expr.smartMul e1148) derivative_31_12)).trans (by with_unfolding_all rfl)

theorem derivative_1156_12 : e1156.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_12 derivative_1155_12).trans (by with_unfolding_all rfl)

theorem derivative_1157_12 : e1157.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1156_12) (congrArg (Expr.smartMul e1156) derivative_32_12)).trans (by with_unfolding_all rfl)

theorem derivative_1158_12 : e1158.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1157_12 derivative_1157_12).trans (by with_unfolding_all rfl)

theorem derivative_1159_12 : e1159.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1158_12).trans (by with_unfolding_all rfl)

theorem derivative_1160_12 : e1160.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1159_12) (congrArg (Expr.smartMul e1159) derivative_199_12)).trans (by with_unfolding_all rfl)

theorem derivative_1161_12 : e1161.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1160_12) (congrArg (Expr.smartMul e1160) derivative_197_12)).trans (by with_unfolding_all rfl)

theorem derivative_1162_12 : e1162.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1161_12) (congrArg (Expr.smartMul e1161) derivative_68_12)).trans (by with_unfolding_all rfl)

theorem derivative_1163_12 : e1163.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1156_12) (congrArg (Expr.smartMul e1156) derivative_67_12)).trans (by with_unfolding_all rfl)

theorem derivative_1164_12 : e1164.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1163_12) (congrArg (Expr.smartMul e1163) derivative_69_12)).trans (by with_unfolding_all rfl)

theorem derivative_1165_12 : e1165.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1162_12 derivative_1164_12).trans (by with_unfolding_all rfl)

theorem derivative_1166_12 : e1166.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1149_12 derivative_1165_12).trans (by with_unfolding_all rfl)

theorem derivative_1167_12 : e1167.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1166_12) (congrArg (Expr.smartMul e1166) derivative_66_12)).trans (by with_unfolding_all rfl)

theorem derivative_1168_12 : e1168.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1160_12) (congrArg (Expr.smartMul e1160) derivative_42_12)).trans (by with_unfolding_all rfl)

theorem derivative_1169_12 : e1169.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1156_12) (congrArg (Expr.smartMul e1156) derivative_26_12)).trans (by with_unfolding_all rfl)

theorem derivative_1170_12 : e1170.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1169_12).trans (by with_unfolding_all rfl)

theorem derivative_1171_12 : e1171.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1168_12 derivative_1170_12).trans (by with_unfolding_all rfl)

theorem derivative_1172_12 : e1172.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1171_12) (congrArg (Expr.smartMul e1171) derivative_52_12)).trans (by with_unfolding_all rfl)

theorem derivative_1173_12 : e1173.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1156_12) (congrArg (Expr.smartMul e1156) derivative_42_12)).trans (by with_unfolding_all rfl)

theorem derivative_1174_12 : e1174.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1160_12) (congrArg (Expr.smartMul e1160) derivative_26_12)).trans (by with_unfolding_all rfl)

theorem derivative_1175_12 : e1175.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_12 derivative_1174_12).trans (by with_unfolding_all rfl)

theorem derivative_1176_12 : e1176.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1175_12) (congrArg (Expr.smartMul e1175) derivative_45_12)).trans (by with_unfolding_all rfl)

theorem derivative_1177_12 : e1177.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1176_12 derivative_1176_12).trans (by with_unfolding_all rfl)

theorem derivative_1178_12 : e1178.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1177_12).trans (by with_unfolding_all rfl)

theorem derivative_1179_12 : e1179.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e214) derivative_1178_12) (congrArg (Expr.smartMul e1178) derivative_214_12)).trans (by with_unfolding_all rfl)

theorem derivative_1180_12 : e1180.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1179_12) (congrArg (Expr.smartMul e1179) derivative_42_12)).trans (by with_unfolding_all rfl)

theorem derivative_1181_12 : e1181.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1175_12) (congrArg (Expr.smartMul e1175) derivative_26_12)).trans (by with_unfolding_all rfl)

theorem derivative_1182_12 : e1182.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1180_12 derivative_1181_12).trans (by with_unfolding_all rfl)

theorem derivative_1183_12 : e1183.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1182_12) (congrArg (Expr.smartMul e1182) derivative_56_12)).trans (by with_unfolding_all rfl)

theorem derivative_1184_12 : e1184.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1172_12 derivative_1183_12).trans (by with_unfolding_all rfl)

theorem derivative_1185_12 : e1185.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1184_12) (congrArg (Expr.smartMul e1184) derivative_207_12)).trans (by with_unfolding_all rfl)

theorem derivative_1186_12 : e1186.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1185_12) (congrArg (Expr.smartMul e1185) derivative_63_12)).trans (by with_unfolding_all rfl)

theorem derivative_1187_12 : e1187.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1179_12) (congrArg (Expr.smartMul e1179) derivative_38_12)).trans (by with_unfolding_all rfl)

theorem derivative_1188_12 : e1188.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1160_12) (congrArg (Expr.smartMul e1160) derivative_49_12)).trans (by with_unfolding_all rfl)

theorem derivative_1189_12 : e1189.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1187_12 derivative_1188_12).trans (by with_unfolding_all rfl)

theorem derivative_1190_12 : e1190.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1189_12) (congrArg (Expr.smartMul e1189) derivative_65_12)).trans (by with_unfolding_all rfl)

theorem derivative_1191_12 : e1191.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1186_12 derivative_1190_12).trans (by with_unfolding_all rfl)

theorem derivative_1192_12 : e1192.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1191_12) (congrArg (Expr.smartMul e1191) derivative_71_12)).trans (by with_unfolding_all rfl)

theorem derivative_1193_12 : e1193.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1167_12 derivative_1192_12).trans (by with_unfolding_all rfl)

theorem derivative_1194_12 : e1194.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e217) derivative_1182_12) (congrArg (Expr.smartMul e1182) derivative_217_12)).trans (by with_unfolding_all rfl)

theorem derivative_1195_12 : e1195.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1194_12) (congrArg (Expr.smartMul e1194) derivative_60_12)).trans (by with_unfolding_all rfl)

theorem derivative_1196_12 : e1196.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1175_12) (congrArg (Expr.smartMul e1175) derivative_42_12)).trans (by with_unfolding_all rfl)

theorem derivative_1197_12 : e1197.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1179_12) (congrArg (Expr.smartMul e1179) derivative_26_12)).trans (by with_unfolding_all rfl)

theorem derivative_1198_12 : e1198.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1197_12).trans (by with_unfolding_all rfl)

theorem derivative_1199_12 : e1199.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1196_12 derivative_1198_12).trans (by with_unfolding_all rfl)

theorem derivative_1200_12 : e1200.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1199_12) (congrArg (Expr.smartMul e1199) derivative_61_12)).trans (by with_unfolding_all rfl)

theorem derivative_1201_12 : e1201.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1195_12 derivative_1200_12).trans (by with_unfolding_all rfl)

theorem derivative_1202_12 : e1202.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1201_12) (congrArg (Expr.smartMul e1201) derivative_73_12)).trans (by with_unfolding_all rfl)

theorem derivative_1203_12 : e1203.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_12 derivative_1202_12).trans (by with_unfolding_all rfl)

theorem derivative_1204_12 : e1204.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1201_12) (congrArg (Expr.smartMul e1201) derivative_62_12)).trans (by with_unfolding_all rfl)

theorem derivative_1205_12 : e1205.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1204_12 derivative_1204_12).trans (by with_unfolding_all rfl)

theorem derivative_1206_12 : e1206.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1205_12) (congrArg (Expr.smartMul e1205) derivative_227_12)).trans (by with_unfolding_all rfl)

theorem derivative_1207_12 : e1207.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e225) derivative_1206_12) (congrArg (Expr.smartMul e1206) derivative_225_12)).trans (by with_unfolding_all rfl)

theorem derivative_1208_12 : e1208.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1207_12) (congrArg (Expr.smartMul e1207) derivative_62_12)).trans (by with_unfolding_all rfl)

theorem derivative_1209_12 : e1209.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1201_12) (congrArg (Expr.smartMul e1201) derivative_90_12)).trans (by with_unfolding_all rfl)

theorem derivative_1210_12 : e1210.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_12 derivative_1209_12).trans (by with_unfolding_all rfl)

theorem derivative_1211_12 : e1211.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1210_12) (congrArg (Expr.smartMul e1210) derivative_91_12)).trans (by with_unfolding_all rfl)

theorem derivative_1212_12 : e1212.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1211_12 derivative_1211_12).trans (by with_unfolding_all rfl)

theorem derivative_1213_12 : e1213.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1212_12).trans (by with_unfolding_all rfl)

theorem derivative_1214_12 : e1214.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e222) derivative_1213_12) (congrArg (Expr.smartMul e1213) derivative_222_12)).trans (by with_unfolding_all rfl)

theorem derivative_1215_12 : e1215.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e220) derivative_1214_12) (congrArg (Expr.smartMul e1214) derivative_220_12)).trans (by with_unfolding_all rfl)

theorem derivative_1216_12 : e1216.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1215_12) (congrArg (Expr.smartMul e1215) derivative_126_12)).trans (by with_unfolding_all rfl)

theorem derivative_1217_12 : e1217.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1210_12) (congrArg (Expr.smartMul e1210) derivative_67_12)).trans (by with_unfolding_all rfl)

theorem derivative_1218_12 : e1218.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1217_12) (congrArg (Expr.smartMul e1217) derivative_127_12)).trans (by with_unfolding_all rfl)

theorem derivative_1219_12 : e1219.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1216_12 derivative_1218_12).trans (by with_unfolding_all rfl)

theorem derivative_1220_12 : e1220.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1203_12 derivative_1219_12).trans (by with_unfolding_all rfl)

theorem derivative_1221_12 : e1221.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1220_12) (congrArg (Expr.smartMul e1220) derivative_125_12)).trans (by with_unfolding_all rfl)

theorem derivative_1222_12 : e1222.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1214_12) (congrArg (Expr.smartMul e1214) derivative_101_12)).trans (by with_unfolding_all rfl)

theorem derivative_1223_12 : e1223.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1210_12) (congrArg (Expr.smartMul e1210) derivative_86_12)).trans (by with_unfolding_all rfl)

theorem derivative_1224_12 : e1224.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1223_12).trans (by with_unfolding_all rfl)

theorem derivative_1225_12 : e1225.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1222_12 derivative_1224_12).trans (by with_unfolding_all rfl)

theorem derivative_1226_12 : e1226.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1225_12) (congrArg (Expr.smartMul e1225) derivative_111_12)).trans (by with_unfolding_all rfl)

theorem derivative_1227_12 : e1227.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1210_12) (congrArg (Expr.smartMul e1210) derivative_101_12)).trans (by with_unfolding_all rfl)

theorem derivative_1228_12 : e1228.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1214_12) (congrArg (Expr.smartMul e1214) derivative_86_12)).trans (by with_unfolding_all rfl)

theorem derivative_1229_12 : e1229.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_12 derivative_1228_12).trans (by with_unfolding_all rfl)

theorem derivative_1230_12 : e1230.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1229_12) (congrArg (Expr.smartMul e1229) derivative_104_12)).trans (by with_unfolding_all rfl)

theorem derivative_1231_12 : e1231.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1230_12 derivative_1230_12).trans (by with_unfolding_all rfl)

theorem derivative_1232_12 : e1232.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1231_12).trans (by with_unfolding_all rfl)

theorem derivative_1233_12 : e1233.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e237) derivative_1232_12) (congrArg (Expr.smartMul e1232) derivative_237_12)).trans (by with_unfolding_all rfl)

theorem derivative_1234_12 : e1234.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1233_12) (congrArg (Expr.smartMul e1233) derivative_101_12)).trans (by with_unfolding_all rfl)

theorem derivative_1235_12 : e1235.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1229_12) (congrArg (Expr.smartMul e1229) derivative_86_12)).trans (by with_unfolding_all rfl)

theorem derivative_1236_12 : e1236.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1234_12 derivative_1235_12).trans (by with_unfolding_all rfl)

theorem derivative_1237_12 : e1237.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1236_12) (congrArg (Expr.smartMul e1236) derivative_115_12)).trans (by with_unfolding_all rfl)

theorem derivative_1238_12 : e1238.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1226_12 derivative_1237_12).trans (by with_unfolding_all rfl)

theorem derivative_1239_12 : e1239.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e230) derivative_1238_12) (congrArg (Expr.smartMul e1238) derivative_230_12)).trans (by with_unfolding_all rfl)

theorem derivative_1240_12 : e1240.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1239_12) (congrArg (Expr.smartMul e1239) derivative_122_12)).trans (by with_unfolding_all rfl)

theorem derivative_1241_12 : e1241.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1233_12) (congrArg (Expr.smartMul e1233) derivative_97_12)).trans (by with_unfolding_all rfl)

theorem derivative_1242_12 : e1242.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1214_12) (congrArg (Expr.smartMul e1214) derivative_108_12)).trans (by with_unfolding_all rfl)

theorem derivative_1243_12 : e1243.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1241_12 derivative_1242_12).trans (by with_unfolding_all rfl)

theorem derivative_1244_12 : e1244.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1243_12) (congrArg (Expr.smartMul e1243) derivative_124_12)).trans (by with_unfolding_all rfl)

theorem derivative_1245_12 : e1245.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1240_12 derivative_1244_12).trans (by with_unfolding_all rfl)

theorem derivative_1246_12 : e1246.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1245_12) (congrArg (Expr.smartMul e1245) derivative_129_12)).trans (by with_unfolding_all rfl)

theorem derivative_1247_12 : e1247.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1221_12 derivative_1246_12).trans (by with_unfolding_all rfl)

theorem derivative_1248_12 : e1248.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e240) derivative_1236_12) (congrArg (Expr.smartMul e1236) derivative_240_12)).trans (by with_unfolding_all rfl)

theorem derivative_1249_12 : e1249.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1248_12) (congrArg (Expr.smartMul e1248) derivative_119_12)).trans (by with_unfolding_all rfl)

theorem derivative_1250_12 : e1250.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1229_12) (congrArg (Expr.smartMul e1229) derivative_101_12)).trans (by with_unfolding_all rfl)

theorem derivative_1251_12 : e1251.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1233_12) (congrArg (Expr.smartMul e1233) derivative_86_12)).trans (by with_unfolding_all rfl)

theorem derivative_1252_12 : e1252.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1251_12).trans (by with_unfolding_all rfl)

theorem derivative_1253_12 : e1253.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1250_12 derivative_1252_12).trans (by with_unfolding_all rfl)

theorem derivative_1254_12 : e1254.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1253_12) (congrArg (Expr.smartMul e1253) derivative_120_12)).trans (by with_unfolding_all rfl)

theorem derivative_1255_12 : e1255.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1249_12 derivative_1254_12).trans (by with_unfolding_all rfl)

theorem derivative_1256_12 : e1256.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1255_12) (congrArg (Expr.smartMul e1255) derivative_73_12)).trans (by with_unfolding_all rfl)

theorem derivative_1257_12 : e1257.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_12 derivative_1256_12).trans (by with_unfolding_all rfl)

theorem derivative_1258_12 : e1258.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1255_12) (congrArg (Expr.smartMul e1255) derivative_121_12)).trans (by with_unfolding_all rfl)

theorem derivative_1259_12 : e1259.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1258_12 derivative_1258_12).trans (by with_unfolding_all rfl)

theorem derivative_1260_12 : e1260.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e250) derivative_1259_12) (congrArg (Expr.smartMul e1259) derivative_250_12)).trans (by with_unfolding_all rfl)

theorem derivative_1261_12 : e1261.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1260_12) (congrArg (Expr.smartMul e1260) derivative_248_12)).trans (by with_unfolding_all rfl)

theorem derivative_1262_12 : e1262.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1261_12) (congrArg (Expr.smartMul e1261) derivative_121_12)).trans (by with_unfolding_all rfl)

theorem derivative_1263_12 : e1263.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1255_12) (congrArg (Expr.smartMul e1255) derivative_147_12)).trans (by with_unfolding_all rfl)

theorem derivative_1264_12 : e1264.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_12 derivative_1263_12).trans (by with_unfolding_all rfl)

theorem derivative_1265_12 : e1265.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1264_12) (congrArg (Expr.smartMul e1264) derivative_148_12)).trans (by with_unfolding_all rfl)

theorem derivative_1266_12 : e1266.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1265_12 derivative_1265_12).trans (by with_unfolding_all rfl)

theorem derivative_1267_12 : e1267.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1266_12).trans (by with_unfolding_all rfl)

theorem derivative_1268_12 : e1268.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1267_12) (congrArg (Expr.smartMul e1267) derivative_245_12)).trans (by with_unfolding_all rfl)

theorem derivative_1269_12 : e1269.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1268_12) (congrArg (Expr.smartMul e1268) derivative_243_12)).trans (by with_unfolding_all rfl)

theorem derivative_1270_12 : e1270.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1269_12) (congrArg (Expr.smartMul e1269) derivative_183_12)).trans (by with_unfolding_all rfl)

theorem derivative_1271_12 : e1271.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1264_12) (congrArg (Expr.smartMul e1264) derivative_67_12)).trans (by with_unfolding_all rfl)

theorem derivative_1272_12 : e1272.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1271_12) (congrArg (Expr.smartMul e1271) derivative_184_12)).trans (by with_unfolding_all rfl)

theorem derivative_1273_12 : e1273.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1270_12 derivative_1272_12).trans (by with_unfolding_all rfl)

theorem derivative_1274_12 : e1274.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1257_12 derivative_1273_12).trans (by with_unfolding_all rfl)

theorem derivative_1275_12 : e1275.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1274_12) (congrArg (Expr.smartMul e1274) derivative_182_12)).trans (by with_unfolding_all rfl)

theorem derivative_1276_12 : e1276.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1268_12) (congrArg (Expr.smartMul e1268) derivative_158_12)).trans (by with_unfolding_all rfl)

theorem derivative_1277_12 : e1277.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1264_12) (congrArg (Expr.smartMul e1264) derivative_143_12)).trans (by with_unfolding_all rfl)

theorem derivative_1278_12 : e1278.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1277_12).trans (by with_unfolding_all rfl)

theorem derivative_1279_12 : e1279.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1276_12 derivative_1278_12).trans (by with_unfolding_all rfl)

theorem derivative_1280_12 : e1280.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1279_12) (congrArg (Expr.smartMul e1279) derivative_168_12)).trans (by with_unfolding_all rfl)

theorem derivative_1281_12 : e1281.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1264_12) (congrArg (Expr.smartMul e1264) derivative_158_12)).trans (by with_unfolding_all rfl)

theorem derivative_1282_12 : e1282.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1268_12) (congrArg (Expr.smartMul e1268) derivative_143_12)).trans (by with_unfolding_all rfl)

theorem derivative_1283_12 : e1283.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1281_12 derivative_1282_12).trans (by with_unfolding_all rfl)

theorem derivative_1284_12 : e1284.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1283_12) (congrArg (Expr.smartMul e1283) derivative_161_12)).trans (by with_unfolding_all rfl)

theorem derivative_1285_12 : e1285.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1284_12 derivative_1284_12).trans (by with_unfolding_all rfl)

theorem derivative_1286_12 : e1286.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1285_12).trans (by with_unfolding_all rfl)

theorem derivative_1287_12 : e1287.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1286_12) (congrArg (Expr.smartMul e1286) derivative_260_12)).trans (by with_unfolding_all rfl)

theorem derivative_1288_12 : e1288.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1287_12) (congrArg (Expr.smartMul e1287) derivative_158_12)).trans (by with_unfolding_all rfl)

theorem derivative_1289_12 : e1289.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1283_12) (congrArg (Expr.smartMul e1283) derivative_143_12)).trans (by with_unfolding_all rfl)

theorem derivative_1290_12 : e1290.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1288_12 derivative_1289_12).trans (by with_unfolding_all rfl)

theorem derivative_1291_12 : e1291.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1290_12) (congrArg (Expr.smartMul e1290) derivative_172_12)).trans (by with_unfolding_all rfl)

theorem derivative_1292_12 : e1292.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1280_12 derivative_1291_12).trans (by with_unfolding_all rfl)

theorem derivative_1293_12 : e1293.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1292_12) (congrArg (Expr.smartMul e1292) derivative_253_12)).trans (by with_unfolding_all rfl)

theorem derivative_1294_12 : e1294.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1293_12) (congrArg (Expr.smartMul e1293) derivative_179_12)).trans (by with_unfolding_all rfl)

theorem derivative_1295_12 : e1295.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1287_12) (congrArg (Expr.smartMul e1287) derivative_154_12)).trans (by with_unfolding_all rfl)

theorem derivative_1296_12 : e1296.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1268_12) (congrArg (Expr.smartMul e1268) derivative_165_12)).trans (by with_unfolding_all rfl)

theorem derivative_1297_12 : e1297.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1295_12 derivative_1296_12).trans (by with_unfolding_all rfl)

theorem derivative_1298_12 : e1298.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1297_12) (congrArg (Expr.smartMul e1297) derivative_181_12)).trans (by with_unfolding_all rfl)

theorem derivative_1299_12 : e1299.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1294_12 derivative_1298_12).trans (by with_unfolding_all rfl)

theorem derivative_1300_12 : e1300.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1299_12) (congrArg (Expr.smartMul e1299) derivative_186_12)).trans (by with_unfolding_all rfl)

theorem derivative_1301_12 : e1301.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1275_12 derivative_1300_12).trans (by with_unfolding_all rfl)

theorem derivative_1302_12 : e1302.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1290_12) (congrArg (Expr.smartMul e1290) derivative_263_12)).trans (by with_unfolding_all rfl)

theorem derivative_1303_12 : e1303.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1302_12) (congrArg (Expr.smartMul e1302) derivative_176_12)).trans (by with_unfolding_all rfl)

theorem derivative_1304_12 : e1304.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1283_12) (congrArg (Expr.smartMul e1283) derivative_158_12)).trans (by with_unfolding_all rfl)

theorem derivative_1305_12 : e1305.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1287_12) (congrArg (Expr.smartMul e1287) derivative_143_12)).trans (by with_unfolding_all rfl)

theorem derivative_1306_12 : e1306.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1305_12).trans (by with_unfolding_all rfl)

theorem derivative_1307_12 : e1307.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1304_12 derivative_1306_12).trans (by with_unfolding_all rfl)

theorem derivative_1308_12 : e1308.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1307_12) (congrArg (Expr.smartMul e1307) derivative_177_12)).trans (by with_unfolding_all rfl)

theorem derivative_1309_12 : e1309.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1303_12 derivative_1308_12).trans (by with_unfolding_all rfl)

theorem derivative_1310_12 : e1310.diff ⟨12, by decide⟩ = e1309 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1309_12) (congrArg (Expr.smartMul e1309) derivative_188_12)).trans (by with_unfolding_all rfl)

theorem derivative_1311_12 : e1311.diff ⟨12, by decide⟩ = e1309 := (congrArg₂ Expr.smartAdd derivative_1301_12 derivative_1310_12).trans (by with_unfolding_all rfl)

theorem derivative_194_13 : e194.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_13).trans (by with_unfolding_all rfl)

theorem derivative_1143_13 : e1143.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_13) (congrArg (Expr.smartMul e2) derivative_194_13)).trans (by with_unfolding_all rfl)

theorem derivative_191_13 : e191.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_13) (congrArg (Expr.smartMul e6) derivative_6_13)).trans (by with_unfolding_all rfl)

theorem derivative_192_13 : e192.diff ⟨13, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_13).trans (by with_unfolding_all rfl)

theorem derivative_193_13 : e193.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_13).trans (by with_unfolding_all rfl)

theorem derivative_1144_13 : e1144.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1143_13) (congrArg (Expr.smartMul e1143) derivative_193_13)).trans (by with_unfolding_all rfl)

theorem derivative_1145_13 : e1145.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1144_13) (congrArg (Expr.smartMul e1144) derivative_5_13)).trans (by with_unfolding_all rfl)

theorem derivative_1146_13 : e1146.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_13) (congrArg (Expr.smartMul e2) derivative_6_13)).trans (by with_unfolding_all rfl)

theorem derivative_1147_13 : e1147.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1146_13) (congrArg (Expr.smartMul e1146) derivative_7_13)).trans (by with_unfolding_all rfl)

theorem derivative_1148_13 : e1148.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1145_13 derivative_1147_13).trans (by with_unfolding_all rfl)

theorem derivative_1149_13 : e1149.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1148_13) (congrArg (Expr.smartMul e1148) derivative_10_13)).trans (by with_unfolding_all rfl)

theorem derivative_1150_13 : e1150.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1148_13) (congrArg (Expr.smartMul e1148) derivative_8_13)).trans (by with_unfolding_all rfl)

theorem derivative_1151_13 : e1151.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1150_13 derivative_1150_13).trans (by with_unfolding_all rfl)

theorem derivative_203_13 : e203.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_13) (congrArg (Expr.smartMul e30) derivative_13_13)).trans (by with_unfolding_all rfl)

theorem derivative_204_13 : e204.diff ⟨13, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_13).trans (by with_unfolding_all rfl)

theorem derivative_1152_13 : e1152.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1151_13) (congrArg (Expr.smartMul e1151) derivative_204_13)).trans (by with_unfolding_all rfl)

theorem derivative_200_13 : e200.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_13) (congrArg (Expr.smartMul e30) derivative_30_13)).trans (by with_unfolding_all rfl)

theorem derivative_201_13 : e201.diff ⟨13, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_13).trans (by with_unfolding_all rfl)

theorem derivative_202_13 : e202.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_13).trans (by with_unfolding_all rfl)

theorem derivative_1153_13 : e1153.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1152_13) (congrArg (Expr.smartMul e1152) derivative_202_13)).trans (by with_unfolding_all rfl)

theorem derivative_1154_13 : e1154.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1153_13) (congrArg (Expr.smartMul e1153) derivative_8_13)).trans (by with_unfolding_all rfl)

theorem derivative_1155_13 : e1155.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1148_13) (congrArg (Expr.smartMul e1148) derivative_31_13)).trans (by with_unfolding_all rfl)

theorem derivative_1156_13 : e1156.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_13 derivative_1155_13).trans (by with_unfolding_all rfl)

theorem derivative_1157_13 : e1157.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1156_13) (congrArg (Expr.smartMul e1156) derivative_32_13)).trans (by with_unfolding_all rfl)

theorem derivative_1158_13 : e1158.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1157_13 derivative_1157_13).trans (by with_unfolding_all rfl)

theorem derivative_1159_13 : e1159.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1158_13).trans (by with_unfolding_all rfl)

theorem derivative_1160_13 : e1160.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1159_13) (congrArg (Expr.smartMul e1159) derivative_199_13)).trans (by with_unfolding_all rfl)

theorem derivative_1161_13 : e1161.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1160_13) (congrArg (Expr.smartMul e1160) derivative_197_13)).trans (by with_unfolding_all rfl)

theorem derivative_1162_13 : e1162.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1161_13) (congrArg (Expr.smartMul e1161) derivative_68_13)).trans (by with_unfolding_all rfl)

theorem derivative_1163_13 : e1163.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1156_13) (congrArg (Expr.smartMul e1156) derivative_67_13)).trans (by with_unfolding_all rfl)

theorem derivative_1164_13 : e1164.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1163_13) (congrArg (Expr.smartMul e1163) derivative_69_13)).trans (by with_unfolding_all rfl)

theorem derivative_1165_13 : e1165.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1162_13 derivative_1164_13).trans (by with_unfolding_all rfl)

theorem derivative_1166_13 : e1166.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1149_13 derivative_1165_13).trans (by with_unfolding_all rfl)

theorem derivative_1167_13 : e1167.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1166_13) (congrArg (Expr.smartMul e1166) derivative_66_13)).trans (by with_unfolding_all rfl)

theorem derivative_1168_13 : e1168.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1160_13) (congrArg (Expr.smartMul e1160) derivative_42_13)).trans (by with_unfolding_all rfl)

theorem derivative_1169_13 : e1169.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1156_13) (congrArg (Expr.smartMul e1156) derivative_26_13)).trans (by with_unfolding_all rfl)

theorem derivative_1170_13 : e1170.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1169_13).trans (by with_unfolding_all rfl)

theorem derivative_1171_13 : e1171.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1168_13 derivative_1170_13).trans (by with_unfolding_all rfl)

theorem derivative_1172_13 : e1172.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1171_13) (congrArg (Expr.smartMul e1171) derivative_52_13)).trans (by with_unfolding_all rfl)

theorem derivative_1173_13 : e1173.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1156_13) (congrArg (Expr.smartMul e1156) derivative_42_13)).trans (by with_unfolding_all rfl)

theorem derivative_1174_13 : e1174.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1160_13) (congrArg (Expr.smartMul e1160) derivative_26_13)).trans (by with_unfolding_all rfl)

theorem derivative_1175_13 : e1175.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_13 derivative_1174_13).trans (by with_unfolding_all rfl)

theorem derivative_1176_13 : e1176.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1175_13) (congrArg (Expr.smartMul e1175) derivative_45_13)).trans (by with_unfolding_all rfl)

theorem derivative_1177_13 : e1177.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1176_13 derivative_1176_13).trans (by with_unfolding_all rfl)

theorem derivative_1178_13 : e1178.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1177_13).trans (by with_unfolding_all rfl)

theorem derivative_1179_13 : e1179.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e214) derivative_1178_13) (congrArg (Expr.smartMul e1178) derivative_214_13)).trans (by with_unfolding_all rfl)

theorem derivative_1180_13 : e1180.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1179_13) (congrArg (Expr.smartMul e1179) derivative_42_13)).trans (by with_unfolding_all rfl)

theorem derivative_1181_13 : e1181.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1175_13) (congrArg (Expr.smartMul e1175) derivative_26_13)).trans (by with_unfolding_all rfl)

theorem derivative_1182_13 : e1182.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1180_13 derivative_1181_13).trans (by with_unfolding_all rfl)

theorem derivative_1183_13 : e1183.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1182_13) (congrArg (Expr.smartMul e1182) derivative_56_13)).trans (by with_unfolding_all rfl)

theorem derivative_1184_13 : e1184.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1172_13 derivative_1183_13).trans (by with_unfolding_all rfl)

theorem derivative_1185_13 : e1185.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1184_13) (congrArg (Expr.smartMul e1184) derivative_207_13)).trans (by with_unfolding_all rfl)

theorem derivative_1186_13 : e1186.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1185_13) (congrArg (Expr.smartMul e1185) derivative_63_13)).trans (by with_unfolding_all rfl)

theorem derivative_1187_13 : e1187.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1179_13) (congrArg (Expr.smartMul e1179) derivative_38_13)).trans (by with_unfolding_all rfl)

theorem derivative_1188_13 : e1188.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1160_13) (congrArg (Expr.smartMul e1160) derivative_49_13)).trans (by with_unfolding_all rfl)

theorem derivative_1189_13 : e1189.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1187_13 derivative_1188_13).trans (by with_unfolding_all rfl)

theorem derivative_1190_13 : e1190.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1189_13) (congrArg (Expr.smartMul e1189) derivative_65_13)).trans (by with_unfolding_all rfl)

theorem derivative_1191_13 : e1191.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1186_13 derivative_1190_13).trans (by with_unfolding_all rfl)

theorem derivative_1192_13 : e1192.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1191_13) (congrArg (Expr.smartMul e1191) derivative_71_13)).trans (by with_unfolding_all rfl)

theorem derivative_1193_13 : e1193.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1167_13 derivative_1192_13).trans (by with_unfolding_all rfl)

theorem derivative_1194_13 : e1194.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e217) derivative_1182_13) (congrArg (Expr.smartMul e1182) derivative_217_13)).trans (by with_unfolding_all rfl)

theorem derivative_1195_13 : e1195.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1194_13) (congrArg (Expr.smartMul e1194) derivative_60_13)).trans (by with_unfolding_all rfl)

theorem derivative_1196_13 : e1196.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1175_13) (congrArg (Expr.smartMul e1175) derivative_42_13)).trans (by with_unfolding_all rfl)

theorem derivative_1197_13 : e1197.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1179_13) (congrArg (Expr.smartMul e1179) derivative_26_13)).trans (by with_unfolding_all rfl)

theorem derivative_1198_13 : e1198.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1197_13).trans (by with_unfolding_all rfl)

theorem derivative_1199_13 : e1199.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1196_13 derivative_1198_13).trans (by with_unfolding_all rfl)

theorem derivative_1200_13 : e1200.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1199_13) (congrArg (Expr.smartMul e1199) derivative_61_13)).trans (by with_unfolding_all rfl)

theorem derivative_1201_13 : e1201.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1195_13 derivative_1200_13).trans (by with_unfolding_all rfl)

theorem derivative_1202_13 : e1202.diff ⟨13, by decide⟩ = e1201 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1201_13) (congrArg (Expr.smartMul e1201) derivative_73_13)).trans (by with_unfolding_all rfl)

theorem derivative_1203_13 : e1203.diff ⟨13, by decide⟩ = e1201 := (congrArg₂ Expr.smartAdd derivative_1193_13 derivative_1202_13).trans (by with_unfolding_all rfl)

theorem derivative_1204_13 : e1204.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1201_13) (congrArg (Expr.smartMul e1201) derivative_62_13)).trans (by with_unfolding_all rfl)

theorem derivative_1205_13 : e1205.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1204_13 derivative_1204_13).trans (by with_unfolding_all rfl)

theorem derivative_1206_13 : e1206.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1205_13) (congrArg (Expr.smartMul e1205) derivative_227_13)).trans (by with_unfolding_all rfl)

theorem derivative_1207_13 : e1207.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e225) derivative_1206_13) (congrArg (Expr.smartMul e1206) derivative_225_13)).trans (by with_unfolding_all rfl)

theorem derivative_1208_13 : e1208.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1207_13) (congrArg (Expr.smartMul e1207) derivative_62_13)).trans (by with_unfolding_all rfl)

theorem derivative_1209_13 : e1209.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1201_13) (congrArg (Expr.smartMul e1201) derivative_90_13)).trans (by with_unfolding_all rfl)

theorem derivative_1210_13 : e1210.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_13 derivative_1209_13).trans (by with_unfolding_all rfl)

theorem derivative_1211_13 : e1211.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1210_13) (congrArg (Expr.smartMul e1210) derivative_91_13)).trans (by with_unfolding_all rfl)

theorem derivative_1212_13 : e1212.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1211_13 derivative_1211_13).trans (by with_unfolding_all rfl)

theorem derivative_1213_13 : e1213.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1212_13).trans (by with_unfolding_all rfl)

theorem derivative_1214_13 : e1214.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e222) derivative_1213_13) (congrArg (Expr.smartMul e1213) derivative_222_13)).trans (by with_unfolding_all rfl)

theorem derivative_1215_13 : e1215.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e220) derivative_1214_13) (congrArg (Expr.smartMul e1214) derivative_220_13)).trans (by with_unfolding_all rfl)

theorem derivative_1216_13 : e1216.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1215_13) (congrArg (Expr.smartMul e1215) derivative_126_13)).trans (by with_unfolding_all rfl)

theorem derivative_1217_13 : e1217.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1210_13) (congrArg (Expr.smartMul e1210) derivative_67_13)).trans (by with_unfolding_all rfl)

theorem derivative_1218_13 : e1218.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1217_13) (congrArg (Expr.smartMul e1217) derivative_127_13)).trans (by with_unfolding_all rfl)

theorem derivative_1219_13 : e1219.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1216_13 derivative_1218_13).trans (by with_unfolding_all rfl)

theorem derivative_1220_13 : e1220.diff ⟨13, by decide⟩ = e1201 := (congrArg₂ Expr.smartAdd derivative_1203_13 derivative_1219_13).trans (by with_unfolding_all rfl)

theorem derivative_1221_13 : e1221.diff ⟨13, by decide⟩ = e13483 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1220_13) (congrArg (Expr.smartMul e1220) derivative_125_13)).trans (by with_unfolding_all rfl)

theorem derivative_1222_13 : e1222.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1214_13) (congrArg (Expr.smartMul e1214) derivative_101_13)).trans (by with_unfolding_all rfl)

theorem derivative_1223_13 : e1223.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1210_13) (congrArg (Expr.smartMul e1210) derivative_86_13)).trans (by with_unfolding_all rfl)

theorem derivative_1224_13 : e1224.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1223_13).trans (by with_unfolding_all rfl)

theorem derivative_1225_13 : e1225.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1222_13 derivative_1224_13).trans (by with_unfolding_all rfl)

theorem derivative_1226_13 : e1226.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1225_13) (congrArg (Expr.smartMul e1225) derivative_111_13)).trans (by with_unfolding_all rfl)

theorem derivative_1227_13 : e1227.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1210_13) (congrArg (Expr.smartMul e1210) derivative_101_13)).trans (by with_unfolding_all rfl)

theorem derivative_1228_13 : e1228.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1214_13) (congrArg (Expr.smartMul e1214) derivative_86_13)).trans (by with_unfolding_all rfl)

theorem derivative_1229_13 : e1229.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_13 derivative_1228_13).trans (by with_unfolding_all rfl)

theorem derivative_1230_13 : e1230.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1229_13) (congrArg (Expr.smartMul e1229) derivative_104_13)).trans (by with_unfolding_all rfl)

theorem derivative_1231_13 : e1231.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1230_13 derivative_1230_13).trans (by with_unfolding_all rfl)

theorem derivative_1232_13 : e1232.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1231_13).trans (by with_unfolding_all rfl)

theorem derivative_1233_13 : e1233.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e237) derivative_1232_13) (congrArg (Expr.smartMul e1232) derivative_237_13)).trans (by with_unfolding_all rfl)

theorem derivative_1234_13 : e1234.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1233_13) (congrArg (Expr.smartMul e1233) derivative_101_13)).trans (by with_unfolding_all rfl)

theorem derivative_1235_13 : e1235.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1229_13) (congrArg (Expr.smartMul e1229) derivative_86_13)).trans (by with_unfolding_all rfl)

theorem derivative_1236_13 : e1236.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1234_13 derivative_1235_13).trans (by with_unfolding_all rfl)

theorem derivative_1237_13 : e1237.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1236_13) (congrArg (Expr.smartMul e1236) derivative_115_13)).trans (by with_unfolding_all rfl)

theorem derivative_1238_13 : e1238.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1226_13 derivative_1237_13).trans (by with_unfolding_all rfl)

theorem derivative_1239_13 : e1239.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e230) derivative_1238_13) (congrArg (Expr.smartMul e1238) derivative_230_13)).trans (by with_unfolding_all rfl)

theorem derivative_1240_13 : e1240.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1239_13) (congrArg (Expr.smartMul e1239) derivative_122_13)).trans (by with_unfolding_all rfl)

theorem derivative_1241_13 : e1241.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1233_13) (congrArg (Expr.smartMul e1233) derivative_97_13)).trans (by with_unfolding_all rfl)

theorem derivative_1242_13 : e1242.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1214_13) (congrArg (Expr.smartMul e1214) derivative_108_13)).trans (by with_unfolding_all rfl)

theorem derivative_1243_13 : e1243.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1241_13 derivative_1242_13).trans (by with_unfolding_all rfl)

theorem derivative_1244_13 : e1244.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1243_13) (congrArg (Expr.smartMul e1243) derivative_124_13)).trans (by with_unfolding_all rfl)

theorem derivative_1245_13 : e1245.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1240_13 derivative_1244_13).trans (by with_unfolding_all rfl)

theorem derivative_1246_13 : e1246.diff ⟨13, by decide⟩ = e15008 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1245_13) (congrArg (Expr.smartMul e1245) derivative_129_13)).trans (by with_unfolding_all rfl)

theorem derivative_1247_13 : e1247.diff ⟨13, by decide⟩ = e15009 := (congrArg₂ Expr.smartAdd derivative_1221_13 derivative_1246_13).trans (by with_unfolding_all rfl)

theorem derivative_1248_13 : e1248.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e240) derivative_1236_13) (congrArg (Expr.smartMul e1236) derivative_240_13)).trans (by with_unfolding_all rfl)

theorem derivative_1249_13 : e1249.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1248_13) (congrArg (Expr.smartMul e1248) derivative_119_13)).trans (by with_unfolding_all rfl)

theorem derivative_1250_13 : e1250.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1229_13) (congrArg (Expr.smartMul e1229) derivative_101_13)).trans (by with_unfolding_all rfl)

theorem derivative_1251_13 : e1251.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1233_13) (congrArg (Expr.smartMul e1233) derivative_86_13)).trans (by with_unfolding_all rfl)

theorem derivative_1252_13 : e1252.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1251_13).trans (by with_unfolding_all rfl)

theorem derivative_1253_13 : e1253.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1250_13 derivative_1252_13).trans (by with_unfolding_all rfl)

theorem derivative_1254_13 : e1254.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1253_13) (congrArg (Expr.smartMul e1253) derivative_120_13)).trans (by with_unfolding_all rfl)

theorem derivative_1255_13 : e1255.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1249_13 derivative_1254_13).trans (by with_unfolding_all rfl)

theorem derivative_1256_13 : e1256.diff ⟨13, by decide⟩ = e1255 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1255_13) (congrArg (Expr.smartMul e1255) derivative_73_13)).trans (by with_unfolding_all rfl)

theorem derivative_1257_13 : e1257.diff ⟨13, by decide⟩ = e15010 := (congrArg₂ Expr.smartAdd derivative_1247_13 derivative_1256_13).trans (by with_unfolding_all rfl)

theorem derivative_1258_13 : e1258.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1255_13) (congrArg (Expr.smartMul e1255) derivative_121_13)).trans (by with_unfolding_all rfl)

theorem derivative_1259_13 : e1259.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1258_13 derivative_1258_13).trans (by with_unfolding_all rfl)

theorem derivative_1260_13 : e1260.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e250) derivative_1259_13) (congrArg (Expr.smartMul e1259) derivative_250_13)).trans (by with_unfolding_all rfl)

theorem derivative_1261_13 : e1261.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1260_13) (congrArg (Expr.smartMul e1260) derivative_248_13)).trans (by with_unfolding_all rfl)

theorem derivative_1262_13 : e1262.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1261_13) (congrArg (Expr.smartMul e1261) derivative_121_13)).trans (by with_unfolding_all rfl)

theorem derivative_1263_13 : e1263.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1255_13) (congrArg (Expr.smartMul e1255) derivative_147_13)).trans (by with_unfolding_all rfl)

theorem derivative_1264_13 : e1264.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_13 derivative_1263_13).trans (by with_unfolding_all rfl)

theorem derivative_1265_13 : e1265.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1264_13) (congrArg (Expr.smartMul e1264) derivative_148_13)).trans (by with_unfolding_all rfl)

theorem derivative_1266_13 : e1266.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1265_13 derivative_1265_13).trans (by with_unfolding_all rfl)

theorem derivative_1267_13 : e1267.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1266_13).trans (by with_unfolding_all rfl)

theorem derivative_1268_13 : e1268.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1267_13) (congrArg (Expr.smartMul e1267) derivative_245_13)).trans (by with_unfolding_all rfl)

theorem derivative_1269_13 : e1269.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1268_13) (congrArg (Expr.smartMul e1268) derivative_243_13)).trans (by with_unfolding_all rfl)

theorem derivative_1270_13 : e1270.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1269_13) (congrArg (Expr.smartMul e1269) derivative_183_13)).trans (by with_unfolding_all rfl)

theorem derivative_1271_13 : e1271.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1264_13) (congrArg (Expr.smartMul e1264) derivative_67_13)).trans (by with_unfolding_all rfl)

theorem derivative_1272_13 : e1272.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1271_13) (congrArg (Expr.smartMul e1271) derivative_184_13)).trans (by with_unfolding_all rfl)

theorem derivative_1273_13 : e1273.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1270_13 derivative_1272_13).trans (by with_unfolding_all rfl)

theorem derivative_1274_13 : e1274.diff ⟨13, by decide⟩ = e15010 := (congrArg₂ Expr.smartAdd derivative_1257_13 derivative_1273_13).trans (by with_unfolding_all rfl)

theorem derivative_1275_13 : e1275.diff ⟨13, by decide⟩ = e15011 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1274_13) (congrArg (Expr.smartMul e1274) derivative_182_13)).trans (by with_unfolding_all rfl)

theorem derivative_1276_13 : e1276.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1268_13) (congrArg (Expr.smartMul e1268) derivative_158_13)).trans (by with_unfolding_all rfl)

theorem derivative_1277_13 : e1277.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1264_13) (congrArg (Expr.smartMul e1264) derivative_143_13)).trans (by with_unfolding_all rfl)

theorem derivative_1278_13 : e1278.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1277_13).trans (by with_unfolding_all rfl)

theorem derivative_1279_13 : e1279.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1276_13 derivative_1278_13).trans (by with_unfolding_all rfl)

theorem derivative_1280_13 : e1280.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1279_13) (congrArg (Expr.smartMul e1279) derivative_168_13)).trans (by with_unfolding_all rfl)

theorem derivative_1281_13 : e1281.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1264_13) (congrArg (Expr.smartMul e1264) derivative_158_13)).trans (by with_unfolding_all rfl)

theorem derivative_1282_13 : e1282.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1268_13) (congrArg (Expr.smartMul e1268) derivative_143_13)).trans (by with_unfolding_all rfl)

theorem derivative_1283_13 : e1283.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1281_13 derivative_1282_13).trans (by with_unfolding_all rfl)

theorem derivative_1284_13 : e1284.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1283_13) (congrArg (Expr.smartMul e1283) derivative_161_13)).trans (by with_unfolding_all rfl)

theorem derivative_1285_13 : e1285.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1284_13 derivative_1284_13).trans (by with_unfolding_all rfl)

theorem derivative_1286_13 : e1286.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1285_13).trans (by with_unfolding_all rfl)

theorem derivative_1287_13 : e1287.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1286_13) (congrArg (Expr.smartMul e1286) derivative_260_13)).trans (by with_unfolding_all rfl)

theorem derivative_1288_13 : e1288.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1287_13) (congrArg (Expr.smartMul e1287) derivative_158_13)).trans (by with_unfolding_all rfl)

theorem derivative_1289_13 : e1289.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1283_13) (congrArg (Expr.smartMul e1283) derivative_143_13)).trans (by with_unfolding_all rfl)

theorem derivative_1290_13 : e1290.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1288_13 derivative_1289_13).trans (by with_unfolding_all rfl)

theorem derivative_1291_13 : e1291.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1290_13) (congrArg (Expr.smartMul e1290) derivative_172_13)).trans (by with_unfolding_all rfl)

theorem derivative_1292_13 : e1292.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1280_13 derivative_1291_13).trans (by with_unfolding_all rfl)

theorem derivative_1293_13 : e1293.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1292_13) (congrArg (Expr.smartMul e1292) derivative_253_13)).trans (by with_unfolding_all rfl)

theorem derivative_1294_13 : e1294.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1293_13) (congrArg (Expr.smartMul e1293) derivative_179_13)).trans (by with_unfolding_all rfl)

theorem derivative_1295_13 : e1295.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1287_13) (congrArg (Expr.smartMul e1287) derivative_154_13)).trans (by with_unfolding_all rfl)

theorem derivative_1296_13 : e1296.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1268_13) (congrArg (Expr.smartMul e1268) derivative_165_13)).trans (by with_unfolding_all rfl)

theorem derivative_1297_13 : e1297.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1295_13 derivative_1296_13).trans (by with_unfolding_all rfl)

theorem derivative_1298_13 : e1298.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1297_13) (congrArg (Expr.smartMul e1297) derivative_181_13)).trans (by with_unfolding_all rfl)

theorem derivative_1299_13 : e1299.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1294_13 derivative_1298_13).trans (by with_unfolding_all rfl)

theorem derivative_1300_13 : e1300.diff ⟨13, by decide⟩ = e15012 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1299_13) (congrArg (Expr.smartMul e1299) derivative_186_13)).trans (by with_unfolding_all rfl)

theorem derivative_1301_13 : e1301.diff ⟨13, by decide⟩ = e15013 := (congrArg₂ Expr.smartAdd derivative_1275_13 derivative_1300_13).trans (by with_unfolding_all rfl)

theorem derivative_1302_13 : e1302.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1290_13) (congrArg (Expr.smartMul e1290) derivative_263_13)).trans (by with_unfolding_all rfl)

theorem derivative_1303_13 : e1303.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1302_13) (congrArg (Expr.smartMul e1302) derivative_176_13)).trans (by with_unfolding_all rfl)

theorem derivative_1304_13 : e1304.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1283_13) (congrArg (Expr.smartMul e1283) derivative_158_13)).trans (by with_unfolding_all rfl)

theorem derivative_1305_13 : e1305.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1287_13) (congrArg (Expr.smartMul e1287) derivative_143_13)).trans (by with_unfolding_all rfl)

theorem derivative_1306_13 : e1306.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1305_13).trans (by with_unfolding_all rfl)

theorem derivative_1307_13 : e1307.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1304_13 derivative_1306_13).trans (by with_unfolding_all rfl)

theorem derivative_1308_13 : e1308.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1307_13) (congrArg (Expr.smartMul e1307) derivative_177_13)).trans (by with_unfolding_all rfl)

theorem derivative_1309_13 : e1309.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1303_13 derivative_1308_13).trans (by with_unfolding_all rfl)

theorem derivative_1310_13 : e1310.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1309_13) (congrArg (Expr.smartMul e1309) derivative_188_13)).trans (by with_unfolding_all rfl)

theorem derivative_1311_13 : e1311.diff ⟨13, by decide⟩ = e15013 := (congrArg₂ Expr.smartAdd derivative_1301_13 derivative_1310_13).trans (by with_unfolding_all rfl)

theorem derivative_194_14 : e194.diff ⟨14, by decide⟩ = e15014 := (congrArg Expr.smartNeg derivative_5_14).trans (by with_unfolding_all rfl)

theorem derivative_1143_14 : e1143.diff ⟨14, by decide⟩ = e15015 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_14) (congrArg (Expr.smartMul e2) derivative_194_14)).trans (by with_unfolding_all rfl)

theorem derivative_191_14 : e191.diff ⟨14, by decide⟩ = e15018 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_14) (congrArg (Expr.smartMul e6) derivative_6_14)).trans (by with_unfolding_all rfl)

theorem derivative_192_14 : e192.diff ⟨14, by decide⟩ = e15019 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_14).trans (by with_unfolding_all rfl)

theorem derivative_193_14 : e193.diff ⟨14, by decide⟩ = e15020 := (congrArg Expr.smartNeg derivative_192_14).trans (by with_unfolding_all rfl)

theorem derivative_1144_14 : e1144.diff ⟨14, by decide⟩ = e15022 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1143_14) (congrArg (Expr.smartMul e1143) derivative_193_14)).trans (by with_unfolding_all rfl)

theorem derivative_1145_14 : e1145.diff ⟨14, by decide⟩ = e15025 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1144_14) (congrArg (Expr.smartMul e1144) derivative_5_14)).trans (by with_unfolding_all rfl)

theorem derivative_1146_14 : e1146.diff ⟨14, by decide⟩ = e15026 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_14) (congrArg (Expr.smartMul e2) derivative_6_14)).trans (by with_unfolding_all rfl)

theorem derivative_1147_14 : e1147.diff ⟨14, by decide⟩ = e15029 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1146_14) (congrArg (Expr.smartMul e1146) derivative_7_14)).trans (by with_unfolding_all rfl)

theorem derivative_1148_14 : e1148.diff ⟨14, by decide⟩ = e15030 := (congrArg₂ Expr.smartAdd derivative_1145_14 derivative_1147_14).trans (by with_unfolding_all rfl)

theorem derivative_1149_14 : e1149.diff ⟨14, by decide⟩ = e15031 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1148_14) (congrArg (Expr.smartMul e1148) derivative_10_14)).trans (by with_unfolding_all rfl)

theorem derivative_1150_14 : e1150.diff ⟨14, by decide⟩ = e15034 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1148_14) (congrArg (Expr.smartMul e1148) derivative_8_14)).trans (by with_unfolding_all rfl)

theorem derivative_1151_14 : e1151.diff ⟨14, by decide⟩ = e15035 := (congrArg₂ Expr.smartAdd derivative_1150_14 derivative_1150_14).trans (by with_unfolding_all rfl)

theorem derivative_203_14 : e203.diff ⟨14, by decide⟩ = e15037 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_14) (congrArg (Expr.smartMul e30) derivative_13_14)).trans (by with_unfolding_all rfl)

theorem derivative_204_14 : e204.diff ⟨14, by decide⟩ = e15038 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_14).trans (by with_unfolding_all rfl)

theorem derivative_1152_14 : e1152.diff ⟨14, by decide⟩ = e15040 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1151_14) (congrArg (Expr.smartMul e1151) derivative_204_14)).trans (by with_unfolding_all rfl)

theorem derivative_200_14 : e200.diff ⟨14, by decide⟩ = e15043 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_14) (congrArg (Expr.smartMul e30) derivative_30_14)).trans (by with_unfolding_all rfl)

theorem derivative_201_14 : e201.diff ⟨14, by decide⟩ = e15044 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_14).trans (by with_unfolding_all rfl)

theorem derivative_202_14 : e202.diff ⟨14, by decide⟩ = e15045 := (congrArg Expr.smartNeg derivative_201_14).trans (by with_unfolding_all rfl)

theorem derivative_1153_14 : e1153.diff ⟨14, by decide⟩ = e15047 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1152_14) (congrArg (Expr.smartMul e1152) derivative_202_14)).trans (by with_unfolding_all rfl)

theorem derivative_1154_14 : e1154.diff ⟨14, by decide⟩ = e15050 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1153_14) (congrArg (Expr.smartMul e1153) derivative_8_14)).trans (by with_unfolding_all rfl)

theorem derivative_1155_14 : e1155.diff ⟨14, by decide⟩ = e15053 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1148_14) (congrArg (Expr.smartMul e1148) derivative_31_14)).trans (by with_unfolding_all rfl)

theorem derivative_1156_14 : e1156.diff ⟨14, by decide⟩ = e15054 := (congrArg₂ Expr.smartAdd derivative_1154_14 derivative_1155_14).trans (by with_unfolding_all rfl)

theorem derivative_1157_14 : e1157.diff ⟨14, by decide⟩ = e15057 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1156_14) (congrArg (Expr.smartMul e1156) derivative_32_14)).trans (by with_unfolding_all rfl)

theorem derivative_1158_14 : e1158.diff ⟨14, by decide⟩ = e15058 := (congrArg₂ Expr.smartAdd derivative_1157_14 derivative_1157_14).trans (by with_unfolding_all rfl)

theorem derivative_1159_14 : e1159.diff ⟨14, by decide⟩ = e15059 := (congrArg Expr.smartNeg derivative_1158_14).trans (by with_unfolding_all rfl)

theorem derivative_1160_14 : e1160.diff ⟨14, by decide⟩ = e15062 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1159_14) (congrArg (Expr.smartMul e1159) derivative_199_14)).trans (by with_unfolding_all rfl)

theorem derivative_1161_14 : e1161.diff ⟨14, by decide⟩ = e15065 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1160_14) (congrArg (Expr.smartMul e1160) derivative_197_14)).trans (by with_unfolding_all rfl)

theorem derivative_1162_14 : e1162.diff ⟨14, by decide⟩ = e15068 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1161_14) (congrArg (Expr.smartMul e1161) derivative_68_14)).trans (by with_unfolding_all rfl)

theorem derivative_1163_14 : e1163.diff ⟨14, by decide⟩ = e15069 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1156_14) (congrArg (Expr.smartMul e1156) derivative_67_14)).trans (by with_unfolding_all rfl)

theorem derivative_1164_14 : e1164.diff ⟨14, by decide⟩ = e15072 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1163_14) (congrArg (Expr.smartMul e1163) derivative_69_14)).trans (by with_unfolding_all rfl)

theorem derivative_1165_14 : e1165.diff ⟨14, by decide⟩ = e15073 := (congrArg₂ Expr.smartAdd derivative_1162_14 derivative_1164_14).trans (by with_unfolding_all rfl)

theorem derivative_1166_14 : e1166.diff ⟨14, by decide⟩ = e15074 := (congrArg₂ Expr.smartAdd derivative_1149_14 derivative_1165_14).trans (by with_unfolding_all rfl)

theorem derivative_1167_14 : e1167.diff ⟨14, by decide⟩ = e15077 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1166_14) (congrArg (Expr.smartMul e1166) derivative_66_14)).trans (by with_unfolding_all rfl)

theorem derivative_1168_14 : e1168.diff ⟨14, by decide⟩ = e15078 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1160_14) (congrArg (Expr.smartMul e1160) derivative_42_14)).trans (by with_unfolding_all rfl)

theorem derivative_1169_14 : e1169.diff ⟨14, by decide⟩ = e15079 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1156_14) (congrArg (Expr.smartMul e1156) derivative_26_14)).trans (by with_unfolding_all rfl)

theorem derivative_1170_14 : e1170.diff ⟨14, by decide⟩ = e15080 := (congrArg Expr.smartNeg derivative_1169_14).trans (by with_unfolding_all rfl)

theorem derivative_1171_14 : e1171.diff ⟨14, by decide⟩ = e15081 := (congrArg₂ Expr.smartAdd derivative_1168_14 derivative_1170_14).trans (by with_unfolding_all rfl)

theorem derivative_1172_14 : e1172.diff ⟨14, by decide⟩ = e15084 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1171_14) (congrArg (Expr.smartMul e1171) derivative_52_14)).trans (by with_unfolding_all rfl)

theorem derivative_1173_14 : e1173.diff ⟨14, by decide⟩ = e15085 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1156_14) (congrArg (Expr.smartMul e1156) derivative_42_14)).trans (by with_unfolding_all rfl)

theorem derivative_1174_14 : e1174.diff ⟨14, by decide⟩ = e15086 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1160_14) (congrArg (Expr.smartMul e1160) derivative_26_14)).trans (by with_unfolding_all rfl)

theorem derivative_1175_14 : e1175.diff ⟨14, by decide⟩ = e15087 := (congrArg₂ Expr.smartAdd derivative_1173_14 derivative_1174_14).trans (by with_unfolding_all rfl)

theorem derivative_1176_14 : e1176.diff ⟨14, by decide⟩ = e15090 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1175_14) (congrArg (Expr.smartMul e1175) derivative_45_14)).trans (by with_unfolding_all rfl)

theorem derivative_1177_14 : e1177.diff ⟨14, by decide⟩ = e15091 := (congrArg₂ Expr.smartAdd derivative_1176_14 derivative_1176_14).trans (by with_unfolding_all rfl)

theorem derivative_1178_14 : e1178.diff ⟨14, by decide⟩ = e15092 := (congrArg Expr.smartNeg derivative_1177_14).trans (by with_unfolding_all rfl)

theorem derivative_1179_14 : e1179.diff ⟨14, by decide⟩ = e15095 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e214) derivative_1178_14) (congrArg (Expr.smartMul e1178) derivative_214_14)).trans (by with_unfolding_all rfl)

theorem derivative_1180_14 : e1180.diff ⟨14, by decide⟩ = e15096 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1179_14) (congrArg (Expr.smartMul e1179) derivative_42_14)).trans (by with_unfolding_all rfl)

theorem derivative_1181_14 : e1181.diff ⟨14, by decide⟩ = e15097 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1175_14) (congrArg (Expr.smartMul e1175) derivative_26_14)).trans (by with_unfolding_all rfl)

theorem derivative_1182_14 : e1182.diff ⟨14, by decide⟩ = e15098 := (congrArg₂ Expr.smartAdd derivative_1180_14 derivative_1181_14).trans (by with_unfolding_all rfl)

theorem derivative_1183_14 : e1183.diff ⟨14, by decide⟩ = e15101 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1182_14) (congrArg (Expr.smartMul e1182) derivative_56_14)).trans (by with_unfolding_all rfl)

theorem derivative_1184_14 : e1184.diff ⟨14, by decide⟩ = e15102 := (congrArg₂ Expr.smartAdd derivative_1172_14 derivative_1183_14).trans (by with_unfolding_all rfl)

theorem derivative_1185_14 : e1185.diff ⟨14, by decide⟩ = e15105 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1184_14) (congrArg (Expr.smartMul e1184) derivative_207_14)).trans (by with_unfolding_all rfl)

theorem derivative_1186_14 : e1186.diff ⟨14, by decide⟩ = e15108 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1185_14) (congrArg (Expr.smartMul e1185) derivative_63_14)).trans (by with_unfolding_all rfl)

theorem derivative_1187_14 : e1187.diff ⟨14, by decide⟩ = e15111 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1179_14) (congrArg (Expr.smartMul e1179) derivative_38_14)).trans (by with_unfolding_all rfl)

theorem derivative_1188_14 : e1188.diff ⟨14, by decide⟩ = e15114 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1160_14) (congrArg (Expr.smartMul e1160) derivative_49_14)).trans (by with_unfolding_all rfl)

theorem derivative_1189_14 : e1189.diff ⟨14, by decide⟩ = e15115 := (congrArg₂ Expr.smartAdd derivative_1187_14 derivative_1188_14).trans (by with_unfolding_all rfl)

theorem derivative_1190_14 : e1190.diff ⟨14, by decide⟩ = e15118 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1189_14) (congrArg (Expr.smartMul e1189) derivative_65_14)).trans (by with_unfolding_all rfl)

theorem derivative_1191_14 : e1191.diff ⟨14, by decide⟩ = e15119 := (congrArg₂ Expr.smartAdd derivative_1186_14 derivative_1190_14).trans (by with_unfolding_all rfl)

theorem derivative_1192_14 : e1192.diff ⟨14, by decide⟩ = e15122 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1191_14) (congrArg (Expr.smartMul e1191) derivative_71_14)).trans (by with_unfolding_all rfl)

theorem derivative_1193_14 : e1193.diff ⟨14, by decide⟩ = e15123 := (congrArg₂ Expr.smartAdd derivative_1167_14 derivative_1192_14).trans (by with_unfolding_all rfl)

theorem derivative_1194_14 : e1194.diff ⟨14, by decide⟩ = e15126 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e217) derivative_1182_14) (congrArg (Expr.smartMul e1182) derivative_217_14)).trans (by with_unfolding_all rfl)

theorem derivative_1195_14 : e1195.diff ⟨14, by decide⟩ = e15129 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1194_14) (congrArg (Expr.smartMul e1194) derivative_60_14)).trans (by with_unfolding_all rfl)

theorem derivative_1196_14 : e1196.diff ⟨14, by decide⟩ = e15130 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1175_14) (congrArg (Expr.smartMul e1175) derivative_42_14)).trans (by with_unfolding_all rfl)

theorem derivative_1197_14 : e1197.diff ⟨14, by decide⟩ = e15131 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1179_14) (congrArg (Expr.smartMul e1179) derivative_26_14)).trans (by with_unfolding_all rfl)

theorem derivative_1198_14 : e1198.diff ⟨14, by decide⟩ = e15132 := (congrArg Expr.smartNeg derivative_1197_14).trans (by with_unfolding_all rfl)

theorem derivative_1199_14 : e1199.diff ⟨14, by decide⟩ = e15133 := (congrArg₂ Expr.smartAdd derivative_1196_14 derivative_1198_14).trans (by with_unfolding_all rfl)

theorem derivative_1200_14 : e1200.diff ⟨14, by decide⟩ = e15136 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1199_14) (congrArg (Expr.smartMul e1199) derivative_61_14)).trans (by with_unfolding_all rfl)

theorem derivative_1201_14 : e1201.diff ⟨14, by decide⟩ = e15137 := (congrArg₂ Expr.smartAdd derivative_1195_14 derivative_1200_14).trans (by with_unfolding_all rfl)

theorem derivative_1202_14 : e1202.diff ⟨14, by decide⟩ = e15138 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1201_14) (congrArg (Expr.smartMul e1201) derivative_73_14)).trans (by with_unfolding_all rfl)

theorem derivative_1203_14 : e1203.diff ⟨14, by decide⟩ = e15139 := (congrArg₂ Expr.smartAdd derivative_1193_14 derivative_1202_14).trans (by with_unfolding_all rfl)

theorem derivative_1204_14 : e1204.diff ⟨14, by decide⟩ = e15142 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1201_14) (congrArg (Expr.smartMul e1201) derivative_62_14)).trans (by with_unfolding_all rfl)

theorem derivative_1205_14 : e1205.diff ⟨14, by decide⟩ = e15143 := (congrArg₂ Expr.smartAdd derivative_1204_14 derivative_1204_14).trans (by with_unfolding_all rfl)

theorem derivative_1206_14 : e1206.diff ⟨14, by decide⟩ = e15146 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1205_14) (congrArg (Expr.smartMul e1205) derivative_227_14)).trans (by with_unfolding_all rfl)

theorem derivative_1207_14 : e1207.diff ⟨14, by decide⟩ = e15149 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e225) derivative_1206_14) (congrArg (Expr.smartMul e1206) derivative_225_14)).trans (by with_unfolding_all rfl)

theorem derivative_1208_14 : e1208.diff ⟨14, by decide⟩ = e15152 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1207_14) (congrArg (Expr.smartMul e1207) derivative_62_14)).trans (by with_unfolding_all rfl)

theorem derivative_1209_14 : e1209.diff ⟨14, by decide⟩ = e15155 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1201_14) (congrArg (Expr.smartMul e1201) derivative_90_14)).trans (by with_unfolding_all rfl)

theorem derivative_1210_14 : e1210.diff ⟨14, by decide⟩ = e15156 := (congrArg₂ Expr.smartAdd derivative_1208_14 derivative_1209_14).trans (by with_unfolding_all rfl)

theorem derivative_1211_14 : e1211.diff ⟨14, by decide⟩ = e15159 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1210_14) (congrArg (Expr.smartMul e1210) derivative_91_14)).trans (by with_unfolding_all rfl)

theorem derivative_1212_14 : e1212.diff ⟨14, by decide⟩ = e15160 := (congrArg₂ Expr.smartAdd derivative_1211_14 derivative_1211_14).trans (by with_unfolding_all rfl)

theorem derivative_1213_14 : e1213.diff ⟨14, by decide⟩ = e15161 := (congrArg Expr.smartNeg derivative_1212_14).trans (by with_unfolding_all rfl)

theorem derivative_1214_14 : e1214.diff ⟨14, by decide⟩ = e15164 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e222) derivative_1213_14) (congrArg (Expr.smartMul e1213) derivative_222_14)).trans (by with_unfolding_all rfl)

theorem derivative_1215_14 : e1215.diff ⟨14, by decide⟩ = e15167 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e220) derivative_1214_14) (congrArg (Expr.smartMul e1214) derivative_220_14)).trans (by with_unfolding_all rfl)

theorem derivative_1216_14 : e1216.diff ⟨14, by decide⟩ = e15170 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1215_14) (congrArg (Expr.smartMul e1215) derivative_126_14)).trans (by with_unfolding_all rfl)

theorem derivative_1217_14 : e1217.diff ⟨14, by decide⟩ = e15171 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1210_14) (congrArg (Expr.smartMul e1210) derivative_67_14)).trans (by with_unfolding_all rfl)

theorem derivative_1218_14 : e1218.diff ⟨14, by decide⟩ = e15174 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1217_14) (congrArg (Expr.smartMul e1217) derivative_127_14)).trans (by with_unfolding_all rfl)

theorem derivative_1219_14 : e1219.diff ⟨14, by decide⟩ = e15175 := (congrArg₂ Expr.smartAdd derivative_1216_14 derivative_1218_14).trans (by with_unfolding_all rfl)

theorem derivative_1220_14 : e1220.diff ⟨14, by decide⟩ = e15176 := (congrArg₂ Expr.smartAdd derivative_1203_14 derivative_1219_14).trans (by with_unfolding_all rfl)

theorem derivative_1221_14 : e1221.diff ⟨14, by decide⟩ = e15179 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1220_14) (congrArg (Expr.smartMul e1220) derivative_125_14)).trans (by with_unfolding_all rfl)

theorem derivative_1222_14 : e1222.diff ⟨14, by decide⟩ = e15180 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1214_14) (congrArg (Expr.smartMul e1214) derivative_101_14)).trans (by with_unfolding_all rfl)

theorem derivative_1223_14 : e1223.diff ⟨14, by decide⟩ = e15181 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1210_14) (congrArg (Expr.smartMul e1210) derivative_86_14)).trans (by with_unfolding_all rfl)

theorem derivative_1224_14 : e1224.diff ⟨14, by decide⟩ = e15182 := (congrArg Expr.smartNeg derivative_1223_14).trans (by with_unfolding_all rfl)

theorem derivative_1225_14 : e1225.diff ⟨14, by decide⟩ = e15183 := (congrArg₂ Expr.smartAdd derivative_1222_14 derivative_1224_14).trans (by with_unfolding_all rfl)

theorem derivative_1226_14 : e1226.diff ⟨14, by decide⟩ = e15186 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1225_14) (congrArg (Expr.smartMul e1225) derivative_111_14)).trans (by with_unfolding_all rfl)

theorem derivative_1227_14 : e1227.diff ⟨14, by decide⟩ = e15187 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1210_14) (congrArg (Expr.smartMul e1210) derivative_101_14)).trans (by with_unfolding_all rfl)

theorem derivative_1228_14 : e1228.diff ⟨14, by decide⟩ = e15188 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1214_14) (congrArg (Expr.smartMul e1214) derivative_86_14)).trans (by with_unfolding_all rfl)

theorem derivative_1229_14 : e1229.diff ⟨14, by decide⟩ = e15189 := (congrArg₂ Expr.smartAdd derivative_1227_14 derivative_1228_14).trans (by with_unfolding_all rfl)

theorem derivative_1230_14 : e1230.diff ⟨14, by decide⟩ = e15192 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1229_14) (congrArg (Expr.smartMul e1229) derivative_104_14)).trans (by with_unfolding_all rfl)

theorem derivative_1231_14 : e1231.diff ⟨14, by decide⟩ = e15193 := (congrArg₂ Expr.smartAdd derivative_1230_14 derivative_1230_14).trans (by with_unfolding_all rfl)

theorem derivative_1232_14 : e1232.diff ⟨14, by decide⟩ = e15194 := (congrArg Expr.smartNeg derivative_1231_14).trans (by with_unfolding_all rfl)

theorem derivative_1233_14 : e1233.diff ⟨14, by decide⟩ = e15197 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e237) derivative_1232_14) (congrArg (Expr.smartMul e1232) derivative_237_14)).trans (by with_unfolding_all rfl)

theorem derivative_1234_14 : e1234.diff ⟨14, by decide⟩ = e15198 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1233_14) (congrArg (Expr.smartMul e1233) derivative_101_14)).trans (by with_unfolding_all rfl)

theorem derivative_1235_14 : e1235.diff ⟨14, by decide⟩ = e15199 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1229_14) (congrArg (Expr.smartMul e1229) derivative_86_14)).trans (by with_unfolding_all rfl)

theorem derivative_1236_14 : e1236.diff ⟨14, by decide⟩ = e15200 := (congrArg₂ Expr.smartAdd derivative_1234_14 derivative_1235_14).trans (by with_unfolding_all rfl)

theorem derivative_1237_14 : e1237.diff ⟨14, by decide⟩ = e15203 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1236_14) (congrArg (Expr.smartMul e1236) derivative_115_14)).trans (by with_unfolding_all rfl)

theorem derivative_1238_14 : e1238.diff ⟨14, by decide⟩ = e15204 := (congrArg₂ Expr.smartAdd derivative_1226_14 derivative_1237_14).trans (by with_unfolding_all rfl)

theorem derivative_1239_14 : e1239.diff ⟨14, by decide⟩ = e15207 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e230) derivative_1238_14) (congrArg (Expr.smartMul e1238) derivative_230_14)).trans (by with_unfolding_all rfl)

theorem derivative_1240_14 : e1240.diff ⟨14, by decide⟩ = e15210 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1239_14) (congrArg (Expr.smartMul e1239) derivative_122_14)).trans (by with_unfolding_all rfl)

theorem derivative_1241_14 : e1241.diff ⟨14, by decide⟩ = e15213 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1233_14) (congrArg (Expr.smartMul e1233) derivative_97_14)).trans (by with_unfolding_all rfl)

theorem derivative_1242_14 : e1242.diff ⟨14, by decide⟩ = e15216 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1214_14) (congrArg (Expr.smartMul e1214) derivative_108_14)).trans (by with_unfolding_all rfl)

theorem derivative_1243_14 : e1243.diff ⟨14, by decide⟩ = e15217 := (congrArg₂ Expr.smartAdd derivative_1241_14 derivative_1242_14).trans (by with_unfolding_all rfl)

theorem derivative_1244_14 : e1244.diff ⟨14, by decide⟩ = e15220 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1243_14) (congrArg (Expr.smartMul e1243) derivative_124_14)).trans (by with_unfolding_all rfl)

theorem derivative_1245_14 : e1245.diff ⟨14, by decide⟩ = e15221 := (congrArg₂ Expr.smartAdd derivative_1240_14 derivative_1244_14).trans (by with_unfolding_all rfl)

theorem derivative_1246_14 : e1246.diff ⟨14, by decide⟩ = e15224 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1245_14) (congrArg (Expr.smartMul e1245) derivative_129_14)).trans (by with_unfolding_all rfl)

theorem derivative_1247_14 : e1247.diff ⟨14, by decide⟩ = e15225 := (congrArg₂ Expr.smartAdd derivative_1221_14 derivative_1246_14).trans (by with_unfolding_all rfl)

theorem derivative_1248_14 : e1248.diff ⟨14, by decide⟩ = e15228 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e240) derivative_1236_14) (congrArg (Expr.smartMul e1236) derivative_240_14)).trans (by with_unfolding_all rfl)

theorem derivative_1249_14 : e1249.diff ⟨14, by decide⟩ = e15231 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1248_14) (congrArg (Expr.smartMul e1248) derivative_119_14)).trans (by with_unfolding_all rfl)

theorem derivative_1250_14 : e1250.diff ⟨14, by decide⟩ = e15232 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1229_14) (congrArg (Expr.smartMul e1229) derivative_101_14)).trans (by with_unfolding_all rfl)

theorem derivative_1251_14 : e1251.diff ⟨14, by decide⟩ = e15233 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1233_14) (congrArg (Expr.smartMul e1233) derivative_86_14)).trans (by with_unfolding_all rfl)

theorem derivative_1252_14 : e1252.diff ⟨14, by decide⟩ = e15234 := (congrArg Expr.smartNeg derivative_1251_14).trans (by with_unfolding_all rfl)

theorem derivative_1253_14 : e1253.diff ⟨14, by decide⟩ = e15235 := (congrArg₂ Expr.smartAdd derivative_1250_14 derivative_1252_14).trans (by with_unfolding_all rfl)

theorem derivative_1254_14 : e1254.diff ⟨14, by decide⟩ = e15238 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1253_14) (congrArg (Expr.smartMul e1253) derivative_120_14)).trans (by with_unfolding_all rfl)

theorem derivative_1255_14 : e1255.diff ⟨14, by decide⟩ = e15239 := (congrArg₂ Expr.smartAdd derivative_1249_14 derivative_1254_14).trans (by with_unfolding_all rfl)

theorem derivative_1256_14 : e1256.diff ⟨14, by decide⟩ = e15240 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1255_14) (congrArg (Expr.smartMul e1255) derivative_73_14)).trans (by with_unfolding_all rfl)

theorem derivative_1257_14 : e1257.diff ⟨14, by decide⟩ = e15241 := (congrArg₂ Expr.smartAdd derivative_1247_14 derivative_1256_14).trans (by with_unfolding_all rfl)

theorem derivative_1258_14 : e1258.diff ⟨14, by decide⟩ = e15244 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1255_14) (congrArg (Expr.smartMul e1255) derivative_121_14)).trans (by with_unfolding_all rfl)

theorem derivative_1259_14 : e1259.diff ⟨14, by decide⟩ = e15245 := (congrArg₂ Expr.smartAdd derivative_1258_14 derivative_1258_14).trans (by with_unfolding_all rfl)

theorem derivative_1260_14 : e1260.diff ⟨14, by decide⟩ = e15248 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e250) derivative_1259_14) (congrArg (Expr.smartMul e1259) derivative_250_14)).trans (by with_unfolding_all rfl)

theorem derivative_1261_14 : e1261.diff ⟨14, by decide⟩ = e15251 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1260_14) (congrArg (Expr.smartMul e1260) derivative_248_14)).trans (by with_unfolding_all rfl)

theorem derivative_1262_14 : e1262.diff ⟨14, by decide⟩ = e15254 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1261_14) (congrArg (Expr.smartMul e1261) derivative_121_14)).trans (by with_unfolding_all rfl)

theorem derivative_1263_14 : e1263.diff ⟨14, by decide⟩ = e15257 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1255_14) (congrArg (Expr.smartMul e1255) derivative_147_14)).trans (by with_unfolding_all rfl)

theorem derivative_1264_14 : e1264.diff ⟨14, by decide⟩ = e15258 := (congrArg₂ Expr.smartAdd derivative_1262_14 derivative_1263_14).trans (by with_unfolding_all rfl)

theorem derivative_1265_14 : e1265.diff ⟨14, by decide⟩ = e15261 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1264_14) (congrArg (Expr.smartMul e1264) derivative_148_14)).trans (by with_unfolding_all rfl)

theorem derivative_1266_14 : e1266.diff ⟨14, by decide⟩ = e15262 := (congrArg₂ Expr.smartAdd derivative_1265_14 derivative_1265_14).trans (by with_unfolding_all rfl)

theorem derivative_1267_14 : e1267.diff ⟨14, by decide⟩ = e15263 := (congrArg Expr.smartNeg derivative_1266_14).trans (by with_unfolding_all rfl)

theorem derivative_1268_14 : e1268.diff ⟨14, by decide⟩ = e15266 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1267_14) (congrArg (Expr.smartMul e1267) derivative_245_14)).trans (by with_unfolding_all rfl)

theorem derivative_1269_14 : e1269.diff ⟨14, by decide⟩ = e15269 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1268_14) (congrArg (Expr.smartMul e1268) derivative_243_14)).trans (by with_unfolding_all rfl)

theorem derivative_1270_14 : e1270.diff ⟨14, by decide⟩ = e15272 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1269_14) (congrArg (Expr.smartMul e1269) derivative_183_14)).trans (by with_unfolding_all rfl)

theorem derivative_1271_14 : e1271.diff ⟨14, by decide⟩ = e15273 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1264_14) (congrArg (Expr.smartMul e1264) derivative_67_14)).trans (by with_unfolding_all rfl)

theorem derivative_1272_14 : e1272.diff ⟨14, by decide⟩ = e15276 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1271_14) (congrArg (Expr.smartMul e1271) derivative_184_14)).trans (by with_unfolding_all rfl)

theorem derivative_1273_14 : e1273.diff ⟨14, by decide⟩ = e15277 := (congrArg₂ Expr.smartAdd derivative_1270_14 derivative_1272_14).trans (by with_unfolding_all rfl)

theorem derivative_1274_14 : e1274.diff ⟨14, by decide⟩ = e15278 := (congrArg₂ Expr.smartAdd derivative_1257_14 derivative_1273_14).trans (by with_unfolding_all rfl)

theorem derivative_1275_14 : e1275.diff ⟨14, by decide⟩ = e15281 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1274_14) (congrArg (Expr.smartMul e1274) derivative_182_14)).trans (by with_unfolding_all rfl)

theorem derivative_1276_14 : e1276.diff ⟨14, by decide⟩ = e15282 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1268_14) (congrArg (Expr.smartMul e1268) derivative_158_14)).trans (by with_unfolding_all rfl)

theorem derivative_1277_14 : e1277.diff ⟨14, by decide⟩ = e15283 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1264_14) (congrArg (Expr.smartMul e1264) derivative_143_14)).trans (by with_unfolding_all rfl)

theorem derivative_1278_14 : e1278.diff ⟨14, by decide⟩ = e15284 := (congrArg Expr.smartNeg derivative_1277_14).trans (by with_unfolding_all rfl)

theorem derivative_1279_14 : e1279.diff ⟨14, by decide⟩ = e15285 := (congrArg₂ Expr.smartAdd derivative_1276_14 derivative_1278_14).trans (by with_unfolding_all rfl)

theorem derivative_1280_14 : e1280.diff ⟨14, by decide⟩ = e15288 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1279_14) (congrArg (Expr.smartMul e1279) derivative_168_14)).trans (by with_unfolding_all rfl)

theorem derivative_1281_14 : e1281.diff ⟨14, by decide⟩ = e15289 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1264_14) (congrArg (Expr.smartMul e1264) derivative_158_14)).trans (by with_unfolding_all rfl)

theorem derivative_1282_14 : e1282.diff ⟨14, by decide⟩ = e15290 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1268_14) (congrArg (Expr.smartMul e1268) derivative_143_14)).trans (by with_unfolding_all rfl)

theorem derivative_1283_14 : e1283.diff ⟨14, by decide⟩ = e15291 := (congrArg₂ Expr.smartAdd derivative_1281_14 derivative_1282_14).trans (by with_unfolding_all rfl)

theorem derivative_1284_14 : e1284.diff ⟨14, by decide⟩ = e15294 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1283_14) (congrArg (Expr.smartMul e1283) derivative_161_14)).trans (by with_unfolding_all rfl)

theorem derivative_1285_14 : e1285.diff ⟨14, by decide⟩ = e15295 := (congrArg₂ Expr.smartAdd derivative_1284_14 derivative_1284_14).trans (by with_unfolding_all rfl)

theorem derivative_1286_14 : e1286.diff ⟨14, by decide⟩ = e15296 := (congrArg Expr.smartNeg derivative_1285_14).trans (by with_unfolding_all rfl)

theorem derivative_1287_14 : e1287.diff ⟨14, by decide⟩ = e15299 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1286_14) (congrArg (Expr.smartMul e1286) derivative_260_14)).trans (by with_unfolding_all rfl)

theorem derivative_1288_14 : e1288.diff ⟨14, by decide⟩ = e15300 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1287_14) (congrArg (Expr.smartMul e1287) derivative_158_14)).trans (by with_unfolding_all rfl)

theorem derivative_1289_14 : e1289.diff ⟨14, by decide⟩ = e15301 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1283_14) (congrArg (Expr.smartMul e1283) derivative_143_14)).trans (by with_unfolding_all rfl)

theorem derivative_1290_14 : e1290.diff ⟨14, by decide⟩ = e15302 := (congrArg₂ Expr.smartAdd derivative_1288_14 derivative_1289_14).trans (by with_unfolding_all rfl)

theorem derivative_1291_14 : e1291.diff ⟨14, by decide⟩ = e15305 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1290_14) (congrArg (Expr.smartMul e1290) derivative_172_14)).trans (by with_unfolding_all rfl)

theorem derivative_1292_14 : e1292.diff ⟨14, by decide⟩ = e15306 := (congrArg₂ Expr.smartAdd derivative_1280_14 derivative_1291_14).trans (by with_unfolding_all rfl)

theorem derivative_1293_14 : e1293.diff ⟨14, by decide⟩ = e15309 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1292_14) (congrArg (Expr.smartMul e1292) derivative_253_14)).trans (by with_unfolding_all rfl)

theorem derivative_1294_14 : e1294.diff ⟨14, by decide⟩ = e15312 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1293_14) (congrArg (Expr.smartMul e1293) derivative_179_14)).trans (by with_unfolding_all rfl)

theorem derivative_1295_14 : e1295.diff ⟨14, by decide⟩ = e15315 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1287_14) (congrArg (Expr.smartMul e1287) derivative_154_14)).trans (by with_unfolding_all rfl)

theorem derivative_1296_14 : e1296.diff ⟨14, by decide⟩ = e15318 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1268_14) (congrArg (Expr.smartMul e1268) derivative_165_14)).trans (by with_unfolding_all rfl)

theorem derivative_1297_14 : e1297.diff ⟨14, by decide⟩ = e15319 := (congrArg₂ Expr.smartAdd derivative_1295_14 derivative_1296_14).trans (by with_unfolding_all rfl)

theorem derivative_1298_14 : e1298.diff ⟨14, by decide⟩ = e15322 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1297_14) (congrArg (Expr.smartMul e1297) derivative_181_14)).trans (by with_unfolding_all rfl)

theorem derivative_1299_14 : e1299.diff ⟨14, by decide⟩ = e15323 := (congrArg₂ Expr.smartAdd derivative_1294_14 derivative_1298_14).trans (by with_unfolding_all rfl)

theorem derivative_1300_14 : e1300.diff ⟨14, by decide⟩ = e15326 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1299_14) (congrArg (Expr.smartMul e1299) derivative_186_14)).trans (by with_unfolding_all rfl)

theorem derivative_1301_14 : e1301.diff ⟨14, by decide⟩ = e15327 := (congrArg₂ Expr.smartAdd derivative_1275_14 derivative_1300_14).trans (by with_unfolding_all rfl)

theorem derivative_1302_14 : e1302.diff ⟨14, by decide⟩ = e15330 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1290_14) (congrArg (Expr.smartMul e1290) derivative_263_14)).trans (by with_unfolding_all rfl)

theorem derivative_1303_14 : e1303.diff ⟨14, by decide⟩ = e15333 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1302_14) (congrArg (Expr.smartMul e1302) derivative_176_14)).trans (by with_unfolding_all rfl)

theorem derivative_1304_14 : e1304.diff ⟨14, by decide⟩ = e15334 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1283_14) (congrArg (Expr.smartMul e1283) derivative_158_14)).trans (by with_unfolding_all rfl)

theorem derivative_1305_14 : e1305.diff ⟨14, by decide⟩ = e15335 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1287_14) (congrArg (Expr.smartMul e1287) derivative_143_14)).trans (by with_unfolding_all rfl)

theorem derivative_1306_14 : e1306.diff ⟨14, by decide⟩ = e15336 := (congrArg Expr.smartNeg derivative_1305_14).trans (by with_unfolding_all rfl)

theorem derivative_1307_14 : e1307.diff ⟨14, by decide⟩ = e15337 := (congrArg₂ Expr.smartAdd derivative_1304_14 derivative_1306_14).trans (by with_unfolding_all rfl)

theorem derivative_1308_14 : e1308.diff ⟨14, by decide⟩ = e15340 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1307_14) (congrArg (Expr.smartMul e1307) derivative_177_14)).trans (by with_unfolding_all rfl)

theorem derivative_1309_14 : e1309.diff ⟨14, by decide⟩ = e15341 := (congrArg₂ Expr.smartAdd derivative_1303_14 derivative_1308_14).trans (by with_unfolding_all rfl)

theorem derivative_1310_14 : e1310.diff ⟨14, by decide⟩ = e15342 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1309_14) (congrArg (Expr.smartMul e1309) derivative_188_14)).trans (by with_unfolding_all rfl)

theorem derivative_1311_14 : e1311.diff ⟨14, by decide⟩ = e15343 := (congrArg₂ Expr.smartAdd derivative_1301_14 derivative_1310_14).trans (by with_unfolding_all rfl)

theorem derivative_194_15 : e194.diff ⟨15, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_15).trans (by with_unfolding_all rfl)

theorem derivative_1143_15 : e1143.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_15) (congrArg (Expr.smartMul e2) derivative_194_15)).trans (by with_unfolding_all rfl)

theorem derivative_191_15 : e191.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_15) (congrArg (Expr.smartMul e6) derivative_6_15)).trans (by with_unfolding_all rfl)

theorem derivative_192_15 : e192.diff ⟨15, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_15).trans (by with_unfolding_all rfl)

theorem derivative_193_15 : e193.diff ⟨15, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_15).trans (by with_unfolding_all rfl)

theorem derivative_1144_15 : e1144.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1143_15) (congrArg (Expr.smartMul e1143) derivative_193_15)).trans (by with_unfolding_all rfl)

theorem derivative_1145_15 : e1145.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1144_15) (congrArg (Expr.smartMul e1144) derivative_5_15)).trans (by with_unfolding_all rfl)

theorem derivative_1146_15 : e1146.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_15) (congrArg (Expr.smartMul e2) derivative_6_15)).trans (by with_unfolding_all rfl)

theorem derivative_1147_15 : e1147.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1146_15) (congrArg (Expr.smartMul e1146) derivative_7_15)).trans (by with_unfolding_all rfl)

theorem derivative_1148_15 : e1148.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1145_15 derivative_1147_15).trans (by with_unfolding_all rfl)

theorem derivative_1149_15 : e1149.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1148_15) (congrArg (Expr.smartMul e1148) derivative_10_15)).trans (by with_unfolding_all rfl)

theorem derivative_1150_15 : e1150.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1148_15) (congrArg (Expr.smartMul e1148) derivative_8_15)).trans (by with_unfolding_all rfl)

theorem derivative_1151_15 : e1151.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1150_15 derivative_1150_15).trans (by with_unfolding_all rfl)

theorem derivative_203_15 : e203.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_15) (congrArg (Expr.smartMul e30) derivative_13_15)).trans (by with_unfolding_all rfl)

theorem derivative_204_15 : e204.diff ⟨15, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_15).trans (by with_unfolding_all rfl)

theorem derivative_1152_15 : e1152.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1151_15) (congrArg (Expr.smartMul e1151) derivative_204_15)).trans (by with_unfolding_all rfl)

theorem derivative_200_15 : e200.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_15) (congrArg (Expr.smartMul e30) derivative_30_15)).trans (by with_unfolding_all rfl)

theorem derivative_201_15 : e201.diff ⟨15, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_15).trans (by with_unfolding_all rfl)

theorem derivative_202_15 : e202.diff ⟨15, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_15).trans (by with_unfolding_all rfl)

theorem derivative_1153_15 : e1153.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1152_15) (congrArg (Expr.smartMul e1152) derivative_202_15)).trans (by with_unfolding_all rfl)

theorem derivative_1154_15 : e1154.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1153_15) (congrArg (Expr.smartMul e1153) derivative_8_15)).trans (by with_unfolding_all rfl)

theorem derivative_1155_15 : e1155.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1148_15) (congrArg (Expr.smartMul e1148) derivative_31_15)).trans (by with_unfolding_all rfl)

theorem derivative_1156_15 : e1156.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_15 derivative_1155_15).trans (by with_unfolding_all rfl)

theorem derivative_1157_15 : e1157.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1156_15) (congrArg (Expr.smartMul e1156) derivative_32_15)).trans (by with_unfolding_all rfl)

theorem derivative_1158_15 : e1158.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1157_15 derivative_1157_15).trans (by with_unfolding_all rfl)

theorem derivative_1159_15 : e1159.diff ⟨15, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1158_15).trans (by with_unfolding_all rfl)

theorem derivative_1160_15 : e1160.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1159_15) (congrArg (Expr.smartMul e1159) derivative_199_15)).trans (by with_unfolding_all rfl)

theorem derivative_1161_15 : e1161.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1160_15) (congrArg (Expr.smartMul e1160) derivative_197_15)).trans (by with_unfolding_all rfl)

theorem derivative_1162_15 : e1162.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1161_15) (congrArg (Expr.smartMul e1161) derivative_68_15)).trans (by with_unfolding_all rfl)

theorem derivative_1163_15 : e1163.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1156_15) (congrArg (Expr.smartMul e1156) derivative_67_15)).trans (by with_unfolding_all rfl)

theorem derivative_1164_15 : e1164.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1163_15) (congrArg (Expr.smartMul e1163) derivative_69_15)).trans (by with_unfolding_all rfl)

theorem derivative_1165_15 : e1165.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1162_15 derivative_1164_15).trans (by with_unfolding_all rfl)

theorem derivative_1166_15 : e1166.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1149_15 derivative_1165_15).trans (by with_unfolding_all rfl)

theorem derivative_1167_15 : e1167.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1166_15) (congrArg (Expr.smartMul e1166) derivative_66_15)).trans (by with_unfolding_all rfl)

theorem derivative_1168_15 : e1168.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1160_15) (congrArg (Expr.smartMul e1160) derivative_42_15)).trans (by with_unfolding_all rfl)

theorem derivative_1169_15 : e1169.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1156_15) (congrArg (Expr.smartMul e1156) derivative_26_15)).trans (by with_unfolding_all rfl)

theorem derivative_1170_15 : e1170.diff ⟨15, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1169_15).trans (by with_unfolding_all rfl)

theorem derivative_1171_15 : e1171.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1168_15 derivative_1170_15).trans (by with_unfolding_all rfl)

theorem derivative_1172_15 : e1172.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1171_15) (congrArg (Expr.smartMul e1171) derivative_52_15)).trans (by with_unfolding_all rfl)

theorem derivative_1173_15 : e1173.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1156_15) (congrArg (Expr.smartMul e1156) derivative_42_15)).trans (by with_unfolding_all rfl)

theorem derivative_1174_15 : e1174.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1160_15) (congrArg (Expr.smartMul e1160) derivative_26_15)).trans (by with_unfolding_all rfl)

theorem derivative_1175_15 : e1175.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_15 derivative_1174_15).trans (by with_unfolding_all rfl)

theorem derivative_1176_15 : e1176.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1175_15) (congrArg (Expr.smartMul e1175) derivative_45_15)).trans (by with_unfolding_all rfl)

theorem derivative_1177_15 : e1177.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1176_15 derivative_1176_15).trans (by with_unfolding_all rfl)

theorem derivative_1178_15 : e1178.diff ⟨15, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1177_15).trans (by with_unfolding_all rfl)

theorem derivative_1179_15 : e1179.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e214) derivative_1178_15) (congrArg (Expr.smartMul e1178) derivative_214_15)).trans (by with_unfolding_all rfl)

theorem derivative_1180_15 : e1180.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1179_15) (congrArg (Expr.smartMul e1179) derivative_42_15)).trans (by with_unfolding_all rfl)

theorem derivative_1181_15 : e1181.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1175_15) (congrArg (Expr.smartMul e1175) derivative_26_15)).trans (by with_unfolding_all rfl)

theorem derivative_1182_15 : e1182.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1180_15 derivative_1181_15).trans (by with_unfolding_all rfl)

theorem derivative_1183_15 : e1183.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1182_15) (congrArg (Expr.smartMul e1182) derivative_56_15)).trans (by with_unfolding_all rfl)

theorem derivative_1184_15 : e1184.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1172_15 derivative_1183_15).trans (by with_unfolding_all rfl)

theorem derivative_1185_15 : e1185.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1184_15) (congrArg (Expr.smartMul e1184) derivative_207_15)).trans (by with_unfolding_all rfl)

theorem derivative_1186_15 : e1186.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1185_15) (congrArg (Expr.smartMul e1185) derivative_63_15)).trans (by with_unfolding_all rfl)

theorem derivative_1187_15 : e1187.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1179_15) (congrArg (Expr.smartMul e1179) derivative_38_15)).trans (by with_unfolding_all rfl)

theorem derivative_1188_15 : e1188.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1160_15) (congrArg (Expr.smartMul e1160) derivative_49_15)).trans (by with_unfolding_all rfl)

theorem derivative_1189_15 : e1189.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1187_15 derivative_1188_15).trans (by with_unfolding_all rfl)

theorem derivative_1190_15 : e1190.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1189_15) (congrArg (Expr.smartMul e1189) derivative_65_15)).trans (by with_unfolding_all rfl)

theorem derivative_1191_15 : e1191.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1186_15 derivative_1190_15).trans (by with_unfolding_all rfl)

theorem derivative_1192_15 : e1192.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1191_15) (congrArg (Expr.smartMul e1191) derivative_71_15)).trans (by with_unfolding_all rfl)

theorem derivative_1193_15 : e1193.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1167_15 derivative_1192_15).trans (by with_unfolding_all rfl)

theorem derivative_1194_15 : e1194.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e217) derivative_1182_15) (congrArg (Expr.smartMul e1182) derivative_217_15)).trans (by with_unfolding_all rfl)

theorem derivative_1195_15 : e1195.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1194_15) (congrArg (Expr.smartMul e1194) derivative_60_15)).trans (by with_unfolding_all rfl)

theorem derivative_1196_15 : e1196.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1175_15) (congrArg (Expr.smartMul e1175) derivative_42_15)).trans (by with_unfolding_all rfl)

theorem derivative_1197_15 : e1197.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1179_15) (congrArg (Expr.smartMul e1179) derivative_26_15)).trans (by with_unfolding_all rfl)

theorem derivative_1198_15 : e1198.diff ⟨15, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1197_15).trans (by with_unfolding_all rfl)

theorem derivative_1199_15 : e1199.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1196_15 derivative_1198_15).trans (by with_unfolding_all rfl)

theorem derivative_1200_15 : e1200.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1199_15) (congrArg (Expr.smartMul e1199) derivative_61_15)).trans (by with_unfolding_all rfl)

theorem derivative_1201_15 : e1201.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1195_15 derivative_1200_15).trans (by with_unfolding_all rfl)

theorem derivative_1202_15 : e1202.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1201_15) (congrArg (Expr.smartMul e1201) derivative_73_15)).trans (by with_unfolding_all rfl)

theorem derivative_1203_15 : e1203.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_15 derivative_1202_15).trans (by with_unfolding_all rfl)

theorem derivative_1204_15 : e1204.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1201_15) (congrArg (Expr.smartMul e1201) derivative_62_15)).trans (by with_unfolding_all rfl)

theorem derivative_1205_15 : e1205.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1204_15 derivative_1204_15).trans (by with_unfolding_all rfl)

theorem derivative_1206_15 : e1206.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1205_15) (congrArg (Expr.smartMul e1205) derivative_227_15)).trans (by with_unfolding_all rfl)

theorem derivative_1207_15 : e1207.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e225) derivative_1206_15) (congrArg (Expr.smartMul e1206) derivative_225_15)).trans (by with_unfolding_all rfl)

theorem derivative_1208_15 : e1208.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1207_15) (congrArg (Expr.smartMul e1207) derivative_62_15)).trans (by with_unfolding_all rfl)

theorem derivative_1209_15 : e1209.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1201_15) (congrArg (Expr.smartMul e1201) derivative_90_15)).trans (by with_unfolding_all rfl)

theorem derivative_1210_15 : e1210.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_15 derivative_1209_15).trans (by with_unfolding_all rfl)

theorem derivative_1211_15 : e1211.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1210_15) (congrArg (Expr.smartMul e1210) derivative_91_15)).trans (by with_unfolding_all rfl)

theorem derivative_1212_15 : e1212.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1211_15 derivative_1211_15).trans (by with_unfolding_all rfl)

theorem derivative_1213_15 : e1213.diff ⟨15, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1212_15).trans (by with_unfolding_all rfl)

theorem derivative_1214_15 : e1214.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e222) derivative_1213_15) (congrArg (Expr.smartMul e1213) derivative_222_15)).trans (by with_unfolding_all rfl)

theorem derivative_1215_15 : e1215.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e220) derivative_1214_15) (congrArg (Expr.smartMul e1214) derivative_220_15)).trans (by with_unfolding_all rfl)

theorem derivative_1216_15 : e1216.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1215_15) (congrArg (Expr.smartMul e1215) derivative_126_15)).trans (by with_unfolding_all rfl)

theorem derivative_1217_15 : e1217.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1210_15) (congrArg (Expr.smartMul e1210) derivative_67_15)).trans (by with_unfolding_all rfl)

theorem derivative_1218_15 : e1218.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1217_15) (congrArg (Expr.smartMul e1217) derivative_127_15)).trans (by with_unfolding_all rfl)

theorem derivative_1219_15 : e1219.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1216_15 derivative_1218_15).trans (by with_unfolding_all rfl)

theorem derivative_1220_15 : e1220.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1203_15 derivative_1219_15).trans (by with_unfolding_all rfl)

theorem derivative_1221_15 : e1221.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1220_15) (congrArg (Expr.smartMul e1220) derivative_125_15)).trans (by with_unfolding_all rfl)

theorem derivative_1222_15 : e1222.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1214_15) (congrArg (Expr.smartMul e1214) derivative_101_15)).trans (by with_unfolding_all rfl)

theorem derivative_1223_15 : e1223.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1210_15) (congrArg (Expr.smartMul e1210) derivative_86_15)).trans (by with_unfolding_all rfl)

theorem derivative_1224_15 : e1224.diff ⟨15, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1223_15).trans (by with_unfolding_all rfl)

theorem derivative_1225_15 : e1225.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1222_15 derivative_1224_15).trans (by with_unfolding_all rfl)

theorem derivative_1226_15 : e1226.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1225_15) (congrArg (Expr.smartMul e1225) derivative_111_15)).trans (by with_unfolding_all rfl)

theorem derivative_1227_15 : e1227.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1210_15) (congrArg (Expr.smartMul e1210) derivative_101_15)).trans (by with_unfolding_all rfl)

theorem derivative_1228_15 : e1228.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1214_15) (congrArg (Expr.smartMul e1214) derivative_86_15)).trans (by with_unfolding_all rfl)

theorem derivative_1229_15 : e1229.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_15 derivative_1228_15).trans (by with_unfolding_all rfl)

theorem derivative_1230_15 : e1230.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1229_15) (congrArg (Expr.smartMul e1229) derivative_104_15)).trans (by with_unfolding_all rfl)

theorem derivative_1231_15 : e1231.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1230_15 derivative_1230_15).trans (by with_unfolding_all rfl)

theorem derivative_1232_15 : e1232.diff ⟨15, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1231_15).trans (by with_unfolding_all rfl)

theorem derivative_1233_15 : e1233.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e237) derivative_1232_15) (congrArg (Expr.smartMul e1232) derivative_237_15)).trans (by with_unfolding_all rfl)

theorem derivative_1234_15 : e1234.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1233_15) (congrArg (Expr.smartMul e1233) derivative_101_15)).trans (by with_unfolding_all rfl)

theorem derivative_1235_15 : e1235.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1229_15) (congrArg (Expr.smartMul e1229) derivative_86_15)).trans (by with_unfolding_all rfl)

theorem derivative_1236_15 : e1236.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1234_15 derivative_1235_15).trans (by with_unfolding_all rfl)

theorem derivative_1237_15 : e1237.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1236_15) (congrArg (Expr.smartMul e1236) derivative_115_15)).trans (by with_unfolding_all rfl)

theorem derivative_1238_15 : e1238.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1226_15 derivative_1237_15).trans (by with_unfolding_all rfl)

theorem derivative_1239_15 : e1239.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e230) derivative_1238_15) (congrArg (Expr.smartMul e1238) derivative_230_15)).trans (by with_unfolding_all rfl)

theorem derivative_1240_15 : e1240.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1239_15) (congrArg (Expr.smartMul e1239) derivative_122_15)).trans (by with_unfolding_all rfl)

theorem derivative_1241_15 : e1241.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1233_15) (congrArg (Expr.smartMul e1233) derivative_97_15)).trans (by with_unfolding_all rfl)

theorem derivative_1242_15 : e1242.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1214_15) (congrArg (Expr.smartMul e1214) derivative_108_15)).trans (by with_unfolding_all rfl)

theorem derivative_1243_15 : e1243.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1241_15 derivative_1242_15).trans (by with_unfolding_all rfl)

theorem derivative_1244_15 : e1244.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1243_15) (congrArg (Expr.smartMul e1243) derivative_124_15)).trans (by with_unfolding_all rfl)

theorem derivative_1245_15 : e1245.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1240_15 derivative_1244_15).trans (by with_unfolding_all rfl)

theorem derivative_1246_15 : e1246.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1245_15) (congrArg (Expr.smartMul e1245) derivative_129_15)).trans (by with_unfolding_all rfl)

theorem derivative_1247_15 : e1247.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1221_15 derivative_1246_15).trans (by with_unfolding_all rfl)

theorem derivative_1248_15 : e1248.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e240) derivative_1236_15) (congrArg (Expr.smartMul e1236) derivative_240_15)).trans (by with_unfolding_all rfl)

theorem derivative_1249_15 : e1249.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1248_15) (congrArg (Expr.smartMul e1248) derivative_119_15)).trans (by with_unfolding_all rfl)

theorem derivative_1250_15 : e1250.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1229_15) (congrArg (Expr.smartMul e1229) derivative_101_15)).trans (by with_unfolding_all rfl)

theorem derivative_1251_15 : e1251.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1233_15) (congrArg (Expr.smartMul e1233) derivative_86_15)).trans (by with_unfolding_all rfl)

theorem derivative_1252_15 : e1252.diff ⟨15, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1251_15).trans (by with_unfolding_all rfl)

theorem derivative_1253_15 : e1253.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1250_15 derivative_1252_15).trans (by with_unfolding_all rfl)

theorem derivative_1254_15 : e1254.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1253_15) (congrArg (Expr.smartMul e1253) derivative_120_15)).trans (by with_unfolding_all rfl)

theorem derivative_1255_15 : e1255.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1249_15 derivative_1254_15).trans (by with_unfolding_all rfl)

theorem derivative_1256_15 : e1256.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1255_15) (congrArg (Expr.smartMul e1255) derivative_73_15)).trans (by with_unfolding_all rfl)

theorem derivative_1257_15 : e1257.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_15 derivative_1256_15).trans (by with_unfolding_all rfl)

theorem derivative_1258_15 : e1258.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1255_15) (congrArg (Expr.smartMul e1255) derivative_121_15)).trans (by with_unfolding_all rfl)

theorem derivative_1259_15 : e1259.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1258_15 derivative_1258_15).trans (by with_unfolding_all rfl)

theorem derivative_1260_15 : e1260.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e250) derivative_1259_15) (congrArg (Expr.smartMul e1259) derivative_250_15)).trans (by with_unfolding_all rfl)

theorem derivative_1261_15 : e1261.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1260_15) (congrArg (Expr.smartMul e1260) derivative_248_15)).trans (by with_unfolding_all rfl)

theorem derivative_1262_15 : e1262.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1261_15) (congrArg (Expr.smartMul e1261) derivative_121_15)).trans (by with_unfolding_all rfl)

theorem derivative_1263_15 : e1263.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1255_15) (congrArg (Expr.smartMul e1255) derivative_147_15)).trans (by with_unfolding_all rfl)

theorem derivative_1264_15 : e1264.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_15 derivative_1263_15).trans (by with_unfolding_all rfl)

theorem derivative_1265_15 : e1265.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1264_15) (congrArg (Expr.smartMul e1264) derivative_148_15)).trans (by with_unfolding_all rfl)

theorem derivative_1266_15 : e1266.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1265_15 derivative_1265_15).trans (by with_unfolding_all rfl)

theorem derivative_1267_15 : e1267.diff ⟨15, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1266_15).trans (by with_unfolding_all rfl)

theorem derivative_1268_15 : e1268.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1267_15) (congrArg (Expr.smartMul e1267) derivative_245_15)).trans (by with_unfolding_all rfl)

theorem derivative_1269_15 : e1269.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1268_15) (congrArg (Expr.smartMul e1268) derivative_243_15)).trans (by with_unfolding_all rfl)

theorem derivative_1270_15 : e1270.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1269_15) (congrArg (Expr.smartMul e1269) derivative_183_15)).trans (by with_unfolding_all rfl)

theorem derivative_1271_15 : e1271.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1264_15) (congrArg (Expr.smartMul e1264) derivative_67_15)).trans (by with_unfolding_all rfl)

theorem derivative_1272_15 : e1272.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1271_15) (congrArg (Expr.smartMul e1271) derivative_184_15)).trans (by with_unfolding_all rfl)

theorem derivative_1273_15 : e1273.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1270_15 derivative_1272_15).trans (by with_unfolding_all rfl)

theorem derivative_1274_15 : e1274.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1257_15 derivative_1273_15).trans (by with_unfolding_all rfl)

theorem derivative_1275_15 : e1275.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1274_15) (congrArg (Expr.smartMul e1274) derivative_182_15)).trans (by with_unfolding_all rfl)

theorem derivative_1276_15 : e1276.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1268_15) (congrArg (Expr.smartMul e1268) derivative_158_15)).trans (by with_unfolding_all rfl)

theorem derivative_1277_15 : e1277.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1264_15) (congrArg (Expr.smartMul e1264) derivative_143_15)).trans (by with_unfolding_all rfl)

theorem derivative_1278_15 : e1278.diff ⟨15, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1277_15).trans (by with_unfolding_all rfl)

theorem derivative_1279_15 : e1279.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1276_15 derivative_1278_15).trans (by with_unfolding_all rfl)

theorem derivative_1280_15 : e1280.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1279_15) (congrArg (Expr.smartMul e1279) derivative_168_15)).trans (by with_unfolding_all rfl)

theorem derivative_1281_15 : e1281.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1264_15) (congrArg (Expr.smartMul e1264) derivative_158_15)).trans (by with_unfolding_all rfl)

theorem derivative_1282_15 : e1282.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1268_15) (congrArg (Expr.smartMul e1268) derivative_143_15)).trans (by with_unfolding_all rfl)

theorem derivative_1283_15 : e1283.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1281_15 derivative_1282_15).trans (by with_unfolding_all rfl)

theorem derivative_1284_15 : e1284.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1283_15) (congrArg (Expr.smartMul e1283) derivative_161_15)).trans (by with_unfolding_all rfl)

theorem derivative_1285_15 : e1285.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1284_15 derivative_1284_15).trans (by with_unfolding_all rfl)

theorem derivative_1286_15 : e1286.diff ⟨15, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1285_15).trans (by with_unfolding_all rfl)

theorem derivative_1287_15 : e1287.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1286_15) (congrArg (Expr.smartMul e1286) derivative_260_15)).trans (by with_unfolding_all rfl)

theorem derivative_1288_15 : e1288.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1287_15) (congrArg (Expr.smartMul e1287) derivative_158_15)).trans (by with_unfolding_all rfl)

theorem derivative_1289_15 : e1289.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1283_15) (congrArg (Expr.smartMul e1283) derivative_143_15)).trans (by with_unfolding_all rfl)

theorem derivative_1290_15 : e1290.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1288_15 derivative_1289_15).trans (by with_unfolding_all rfl)

theorem derivative_1291_15 : e1291.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1290_15) (congrArg (Expr.smartMul e1290) derivative_172_15)).trans (by with_unfolding_all rfl)

theorem derivative_1292_15 : e1292.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1280_15 derivative_1291_15).trans (by with_unfolding_all rfl)

theorem derivative_1293_15 : e1293.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1292_15) (congrArg (Expr.smartMul e1292) derivative_253_15)).trans (by with_unfolding_all rfl)

theorem derivative_1294_15 : e1294.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1293_15) (congrArg (Expr.smartMul e1293) derivative_179_15)).trans (by with_unfolding_all rfl)

theorem derivative_1295_15 : e1295.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1287_15) (congrArg (Expr.smartMul e1287) derivative_154_15)).trans (by with_unfolding_all rfl)

theorem derivative_1296_15 : e1296.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1268_15) (congrArg (Expr.smartMul e1268) derivative_165_15)).trans (by with_unfolding_all rfl)

theorem derivative_1297_15 : e1297.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1295_15 derivative_1296_15).trans (by with_unfolding_all rfl)

theorem derivative_1298_15 : e1298.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1297_15) (congrArg (Expr.smartMul e1297) derivative_181_15)).trans (by with_unfolding_all rfl)

theorem derivative_1299_15 : e1299.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1294_15 derivative_1298_15).trans (by with_unfolding_all rfl)

theorem derivative_1300_15 : e1300.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1299_15) (congrArg (Expr.smartMul e1299) derivative_186_15)).trans (by with_unfolding_all rfl)

theorem derivative_1301_15 : e1301.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1275_15 derivative_1300_15).trans (by with_unfolding_all rfl)

theorem derivative_1302_15 : e1302.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1290_15) (congrArg (Expr.smartMul e1290) derivative_263_15)).trans (by with_unfolding_all rfl)

theorem derivative_1303_15 : e1303.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1302_15) (congrArg (Expr.smartMul e1302) derivative_176_15)).trans (by with_unfolding_all rfl)

theorem derivative_1304_15 : e1304.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1283_15) (congrArg (Expr.smartMul e1283) derivative_158_15)).trans (by with_unfolding_all rfl)

theorem derivative_1305_15 : e1305.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1287_15) (congrArg (Expr.smartMul e1287) derivative_143_15)).trans (by with_unfolding_all rfl)

theorem derivative_1306_15 : e1306.diff ⟨15, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1305_15).trans (by with_unfolding_all rfl)

theorem derivative_1307_15 : e1307.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1304_15 derivative_1306_15).trans (by with_unfolding_all rfl)

theorem derivative_1308_15 : e1308.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1307_15) (congrArg (Expr.smartMul e1307) derivative_177_15)).trans (by with_unfolding_all rfl)

theorem derivative_1309_15 : e1309.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1303_15 derivative_1308_15).trans (by with_unfolding_all rfl)

theorem derivative_1310_15 : e1310.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1309_15) (congrArg (Expr.smartMul e1309) derivative_188_15)).trans (by with_unfolding_all rfl)

theorem derivative_1311_15 : e1311.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1301_15 derivative_1310_15).trans (by with_unfolding_all rfl)

theorem derivative_194_16 : e194.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_16).trans (by with_unfolding_all rfl)

theorem derivative_1143_16 : e1143.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_16) (congrArg (Expr.smartMul e2) derivative_194_16)).trans (by with_unfolding_all rfl)

theorem derivative_191_16 : e191.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_16) (congrArg (Expr.smartMul e6) derivative_6_16)).trans (by with_unfolding_all rfl)

theorem derivative_192_16 : e192.diff ⟨16, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_16).trans (by with_unfolding_all rfl)

theorem derivative_193_16 : e193.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_16).trans (by with_unfolding_all rfl)

theorem derivative_1144_16 : e1144.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1143_16) (congrArg (Expr.smartMul e1143) derivative_193_16)).trans (by with_unfolding_all rfl)

theorem derivative_1145_16 : e1145.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1144_16) (congrArg (Expr.smartMul e1144) derivative_5_16)).trans (by with_unfolding_all rfl)

theorem derivative_1146_16 : e1146.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_16) (congrArg (Expr.smartMul e2) derivative_6_16)).trans (by with_unfolding_all rfl)

theorem derivative_1147_16 : e1147.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1146_16) (congrArg (Expr.smartMul e1146) derivative_7_16)).trans (by with_unfolding_all rfl)

theorem derivative_1148_16 : e1148.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1145_16 derivative_1147_16).trans (by with_unfolding_all rfl)

theorem derivative_1149_16 : e1149.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1148_16) (congrArg (Expr.smartMul e1148) derivative_10_16)).trans (by with_unfolding_all rfl)

theorem derivative_1150_16 : e1150.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1148_16) (congrArg (Expr.smartMul e1148) derivative_8_16)).trans (by with_unfolding_all rfl)

theorem derivative_1151_16 : e1151.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1150_16 derivative_1150_16).trans (by with_unfolding_all rfl)

theorem derivative_203_16 : e203.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_16) (congrArg (Expr.smartMul e30) derivative_13_16)).trans (by with_unfolding_all rfl)

theorem derivative_204_16 : e204.diff ⟨16, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_16).trans (by with_unfolding_all rfl)

theorem derivative_1152_16 : e1152.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1151_16) (congrArg (Expr.smartMul e1151) derivative_204_16)).trans (by with_unfolding_all rfl)

theorem derivative_200_16 : e200.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_16) (congrArg (Expr.smartMul e30) derivative_30_16)).trans (by with_unfolding_all rfl)

theorem derivative_201_16 : e201.diff ⟨16, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_16).trans (by with_unfolding_all rfl)

theorem derivative_202_16 : e202.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_16).trans (by with_unfolding_all rfl)

theorem derivative_1153_16 : e1153.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1152_16) (congrArg (Expr.smartMul e1152) derivative_202_16)).trans (by with_unfolding_all rfl)

theorem derivative_1154_16 : e1154.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1153_16) (congrArg (Expr.smartMul e1153) derivative_8_16)).trans (by with_unfolding_all rfl)

theorem derivative_1155_16 : e1155.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1148_16) (congrArg (Expr.smartMul e1148) derivative_31_16)).trans (by with_unfolding_all rfl)

theorem derivative_1156_16 : e1156.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_16 derivative_1155_16).trans (by with_unfolding_all rfl)

theorem derivative_1157_16 : e1157.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1156_16) (congrArg (Expr.smartMul e1156) derivative_32_16)).trans (by with_unfolding_all rfl)

theorem derivative_1158_16 : e1158.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1157_16 derivative_1157_16).trans (by with_unfolding_all rfl)

theorem derivative_1159_16 : e1159.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1158_16).trans (by with_unfolding_all rfl)

theorem derivative_1160_16 : e1160.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1159_16) (congrArg (Expr.smartMul e1159) derivative_199_16)).trans (by with_unfolding_all rfl)

theorem derivative_1161_16 : e1161.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1160_16) (congrArg (Expr.smartMul e1160) derivative_197_16)).trans (by with_unfolding_all rfl)

theorem derivative_1162_16 : e1162.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1161_16) (congrArg (Expr.smartMul e1161) derivative_68_16)).trans (by with_unfolding_all rfl)

theorem derivative_1163_16 : e1163.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1156_16) (congrArg (Expr.smartMul e1156) derivative_67_16)).trans (by with_unfolding_all rfl)

theorem derivative_1164_16 : e1164.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1163_16) (congrArg (Expr.smartMul e1163) derivative_69_16)).trans (by with_unfolding_all rfl)

theorem derivative_1165_16 : e1165.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1162_16 derivative_1164_16).trans (by with_unfolding_all rfl)

theorem derivative_1166_16 : e1166.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1149_16 derivative_1165_16).trans (by with_unfolding_all rfl)

theorem derivative_1167_16 : e1167.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1166_16) (congrArg (Expr.smartMul e1166) derivative_66_16)).trans (by with_unfolding_all rfl)

theorem derivative_1168_16 : e1168.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1160_16) (congrArg (Expr.smartMul e1160) derivative_42_16)).trans (by with_unfolding_all rfl)

theorem derivative_1169_16 : e1169.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1156_16) (congrArg (Expr.smartMul e1156) derivative_26_16)).trans (by with_unfolding_all rfl)

theorem derivative_1170_16 : e1170.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1169_16).trans (by with_unfolding_all rfl)

theorem derivative_1171_16 : e1171.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1168_16 derivative_1170_16).trans (by with_unfolding_all rfl)

theorem derivative_1172_16 : e1172.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1171_16) (congrArg (Expr.smartMul e1171) derivative_52_16)).trans (by with_unfolding_all rfl)

theorem derivative_1173_16 : e1173.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1156_16) (congrArg (Expr.smartMul e1156) derivative_42_16)).trans (by with_unfolding_all rfl)

theorem derivative_1174_16 : e1174.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1160_16) (congrArg (Expr.smartMul e1160) derivative_26_16)).trans (by with_unfolding_all rfl)

theorem derivative_1175_16 : e1175.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_16 derivative_1174_16).trans (by with_unfolding_all rfl)

theorem derivative_1176_16 : e1176.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1175_16) (congrArg (Expr.smartMul e1175) derivative_45_16)).trans (by with_unfolding_all rfl)

theorem derivative_1177_16 : e1177.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1176_16 derivative_1176_16).trans (by with_unfolding_all rfl)

theorem derivative_1178_16 : e1178.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1177_16).trans (by with_unfolding_all rfl)

theorem derivative_1179_16 : e1179.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e214) derivative_1178_16) (congrArg (Expr.smartMul e1178) derivative_214_16)).trans (by with_unfolding_all rfl)

theorem derivative_1180_16 : e1180.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1179_16) (congrArg (Expr.smartMul e1179) derivative_42_16)).trans (by with_unfolding_all rfl)

theorem derivative_1181_16 : e1181.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1175_16) (congrArg (Expr.smartMul e1175) derivative_26_16)).trans (by with_unfolding_all rfl)

theorem derivative_1182_16 : e1182.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1180_16 derivative_1181_16).trans (by with_unfolding_all rfl)

theorem derivative_1183_16 : e1183.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1182_16) (congrArg (Expr.smartMul e1182) derivative_56_16)).trans (by with_unfolding_all rfl)

theorem derivative_1184_16 : e1184.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1172_16 derivative_1183_16).trans (by with_unfolding_all rfl)

theorem derivative_1185_16 : e1185.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1184_16) (congrArg (Expr.smartMul e1184) derivative_207_16)).trans (by with_unfolding_all rfl)

theorem derivative_1186_16 : e1186.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1185_16) (congrArg (Expr.smartMul e1185) derivative_63_16)).trans (by with_unfolding_all rfl)

theorem derivative_1187_16 : e1187.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1179_16) (congrArg (Expr.smartMul e1179) derivative_38_16)).trans (by with_unfolding_all rfl)

theorem derivative_1188_16 : e1188.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1160_16) (congrArg (Expr.smartMul e1160) derivative_49_16)).trans (by with_unfolding_all rfl)

theorem derivative_1189_16 : e1189.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1187_16 derivative_1188_16).trans (by with_unfolding_all rfl)

theorem derivative_1190_16 : e1190.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1189_16) (congrArg (Expr.smartMul e1189) derivative_65_16)).trans (by with_unfolding_all rfl)

theorem derivative_1191_16 : e1191.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1186_16 derivative_1190_16).trans (by with_unfolding_all rfl)

theorem derivative_1192_16 : e1192.diff ⟨16, by decide⟩ = e1191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1191_16) (congrArg (Expr.smartMul e1191) derivative_71_16)).trans (by with_unfolding_all rfl)

theorem derivative_1193_16 : e1193.diff ⟨16, by decide⟩ = e1191 := (congrArg₂ Expr.smartAdd derivative_1167_16 derivative_1192_16).trans (by with_unfolding_all rfl)

theorem derivative_1194_16 : e1194.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e217) derivative_1182_16) (congrArg (Expr.smartMul e1182) derivative_217_16)).trans (by with_unfolding_all rfl)

theorem derivative_1195_16 : e1195.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1194_16) (congrArg (Expr.smartMul e1194) derivative_60_16)).trans (by with_unfolding_all rfl)

theorem derivative_1196_16 : e1196.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1175_16) (congrArg (Expr.smartMul e1175) derivative_42_16)).trans (by with_unfolding_all rfl)

theorem derivative_1197_16 : e1197.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1179_16) (congrArg (Expr.smartMul e1179) derivative_26_16)).trans (by with_unfolding_all rfl)

theorem derivative_1198_16 : e1198.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1197_16).trans (by with_unfolding_all rfl)

theorem derivative_1199_16 : e1199.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1196_16 derivative_1198_16).trans (by with_unfolding_all rfl)

theorem derivative_1200_16 : e1200.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1199_16) (congrArg (Expr.smartMul e1199) derivative_61_16)).trans (by with_unfolding_all rfl)

theorem derivative_1201_16 : e1201.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1195_16 derivative_1200_16).trans (by with_unfolding_all rfl)

theorem derivative_1202_16 : e1202.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1201_16) (congrArg (Expr.smartMul e1201) derivative_73_16)).trans (by with_unfolding_all rfl)

theorem derivative_1203_16 : e1203.diff ⟨16, by decide⟩ = e1191 := (congrArg₂ Expr.smartAdd derivative_1193_16 derivative_1202_16).trans (by with_unfolding_all rfl)

theorem derivative_1204_16 : e1204.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1201_16) (congrArg (Expr.smartMul e1201) derivative_62_16)).trans (by with_unfolding_all rfl)

theorem derivative_1205_16 : e1205.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1204_16 derivative_1204_16).trans (by with_unfolding_all rfl)

theorem derivative_1206_16 : e1206.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1205_16) (congrArg (Expr.smartMul e1205) derivative_227_16)).trans (by with_unfolding_all rfl)

theorem derivative_1207_16 : e1207.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e225) derivative_1206_16) (congrArg (Expr.smartMul e1206) derivative_225_16)).trans (by with_unfolding_all rfl)

theorem derivative_1208_16 : e1208.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1207_16) (congrArg (Expr.smartMul e1207) derivative_62_16)).trans (by with_unfolding_all rfl)

theorem derivative_1209_16 : e1209.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1201_16) (congrArg (Expr.smartMul e1201) derivative_90_16)).trans (by with_unfolding_all rfl)

theorem derivative_1210_16 : e1210.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_16 derivative_1209_16).trans (by with_unfolding_all rfl)

theorem derivative_1211_16 : e1211.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1210_16) (congrArg (Expr.smartMul e1210) derivative_91_16)).trans (by with_unfolding_all rfl)

theorem derivative_1212_16 : e1212.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1211_16 derivative_1211_16).trans (by with_unfolding_all rfl)

theorem derivative_1213_16 : e1213.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1212_16).trans (by with_unfolding_all rfl)

theorem derivative_1214_16 : e1214.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e222) derivative_1213_16) (congrArg (Expr.smartMul e1213) derivative_222_16)).trans (by with_unfolding_all rfl)

theorem derivative_1215_16 : e1215.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e220) derivative_1214_16) (congrArg (Expr.smartMul e1214) derivative_220_16)).trans (by with_unfolding_all rfl)

theorem derivative_1216_16 : e1216.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1215_16) (congrArg (Expr.smartMul e1215) derivative_126_16)).trans (by with_unfolding_all rfl)

theorem derivative_1217_16 : e1217.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1210_16) (congrArg (Expr.smartMul e1210) derivative_67_16)).trans (by with_unfolding_all rfl)

theorem derivative_1218_16 : e1218.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1217_16) (congrArg (Expr.smartMul e1217) derivative_127_16)).trans (by with_unfolding_all rfl)

theorem derivative_1219_16 : e1219.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1216_16 derivative_1218_16).trans (by with_unfolding_all rfl)

theorem derivative_1220_16 : e1220.diff ⟨16, by decide⟩ = e1191 := (congrArg₂ Expr.smartAdd derivative_1203_16 derivative_1219_16).trans (by with_unfolding_all rfl)

theorem derivative_1221_16 : e1221.diff ⟨16, by decide⟩ = e15344 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1220_16) (congrArg (Expr.smartMul e1220) derivative_125_16)).trans (by with_unfolding_all rfl)

theorem derivative_1222_16 : e1222.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1214_16) (congrArg (Expr.smartMul e1214) derivative_101_16)).trans (by with_unfolding_all rfl)

theorem derivative_1223_16 : e1223.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1210_16) (congrArg (Expr.smartMul e1210) derivative_86_16)).trans (by with_unfolding_all rfl)

theorem derivative_1224_16 : e1224.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1223_16).trans (by with_unfolding_all rfl)

theorem derivative_1225_16 : e1225.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1222_16 derivative_1224_16).trans (by with_unfolding_all rfl)

theorem derivative_1226_16 : e1226.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1225_16) (congrArg (Expr.smartMul e1225) derivative_111_16)).trans (by with_unfolding_all rfl)

theorem derivative_1227_16 : e1227.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1210_16) (congrArg (Expr.smartMul e1210) derivative_101_16)).trans (by with_unfolding_all rfl)

theorem derivative_1228_16 : e1228.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1214_16) (congrArg (Expr.smartMul e1214) derivative_86_16)).trans (by with_unfolding_all rfl)

theorem derivative_1229_16 : e1229.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_16 derivative_1228_16).trans (by with_unfolding_all rfl)

theorem derivative_1230_16 : e1230.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1229_16) (congrArg (Expr.smartMul e1229) derivative_104_16)).trans (by with_unfolding_all rfl)

theorem derivative_1231_16 : e1231.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1230_16 derivative_1230_16).trans (by with_unfolding_all rfl)

theorem derivative_1232_16 : e1232.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1231_16).trans (by with_unfolding_all rfl)

theorem derivative_1233_16 : e1233.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e237) derivative_1232_16) (congrArg (Expr.smartMul e1232) derivative_237_16)).trans (by with_unfolding_all rfl)

theorem derivative_1234_16 : e1234.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1233_16) (congrArg (Expr.smartMul e1233) derivative_101_16)).trans (by with_unfolding_all rfl)

theorem derivative_1235_16 : e1235.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1229_16) (congrArg (Expr.smartMul e1229) derivative_86_16)).trans (by with_unfolding_all rfl)

theorem derivative_1236_16 : e1236.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1234_16 derivative_1235_16).trans (by with_unfolding_all rfl)

theorem derivative_1237_16 : e1237.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1236_16) (congrArg (Expr.smartMul e1236) derivative_115_16)).trans (by with_unfolding_all rfl)

theorem derivative_1238_16 : e1238.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1226_16 derivative_1237_16).trans (by with_unfolding_all rfl)

theorem derivative_1239_16 : e1239.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e230) derivative_1238_16) (congrArg (Expr.smartMul e1238) derivative_230_16)).trans (by with_unfolding_all rfl)

theorem derivative_1240_16 : e1240.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1239_16) (congrArg (Expr.smartMul e1239) derivative_122_16)).trans (by with_unfolding_all rfl)

theorem derivative_1241_16 : e1241.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1233_16) (congrArg (Expr.smartMul e1233) derivative_97_16)).trans (by with_unfolding_all rfl)

theorem derivative_1242_16 : e1242.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1214_16) (congrArg (Expr.smartMul e1214) derivative_108_16)).trans (by with_unfolding_all rfl)

theorem derivative_1243_16 : e1243.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1241_16 derivative_1242_16).trans (by with_unfolding_all rfl)

theorem derivative_1244_16 : e1244.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1243_16) (congrArg (Expr.smartMul e1243) derivative_124_16)).trans (by with_unfolding_all rfl)

theorem derivative_1245_16 : e1245.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1240_16 derivative_1244_16).trans (by with_unfolding_all rfl)

theorem derivative_1246_16 : e1246.diff ⟨16, by decide⟩ = e15345 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1245_16) (congrArg (Expr.smartMul e1245) derivative_129_16)).trans (by with_unfolding_all rfl)

theorem derivative_1247_16 : e1247.diff ⟨16, by decide⟩ = e15346 := (congrArg₂ Expr.smartAdd derivative_1221_16 derivative_1246_16).trans (by with_unfolding_all rfl)

theorem derivative_1248_16 : e1248.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e240) derivative_1236_16) (congrArg (Expr.smartMul e1236) derivative_240_16)).trans (by with_unfolding_all rfl)

theorem derivative_1249_16 : e1249.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1248_16) (congrArg (Expr.smartMul e1248) derivative_119_16)).trans (by with_unfolding_all rfl)

theorem derivative_1250_16 : e1250.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1229_16) (congrArg (Expr.smartMul e1229) derivative_101_16)).trans (by with_unfolding_all rfl)

theorem derivative_1251_16 : e1251.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1233_16) (congrArg (Expr.smartMul e1233) derivative_86_16)).trans (by with_unfolding_all rfl)

theorem derivative_1252_16 : e1252.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1251_16).trans (by with_unfolding_all rfl)

theorem derivative_1253_16 : e1253.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1250_16 derivative_1252_16).trans (by with_unfolding_all rfl)

theorem derivative_1254_16 : e1254.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1253_16) (congrArg (Expr.smartMul e1253) derivative_120_16)).trans (by with_unfolding_all rfl)

theorem derivative_1255_16 : e1255.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1249_16 derivative_1254_16).trans (by with_unfolding_all rfl)

theorem derivative_1256_16 : e1256.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1255_16) (congrArg (Expr.smartMul e1255) derivative_73_16)).trans (by with_unfolding_all rfl)

theorem derivative_1257_16 : e1257.diff ⟨16, by decide⟩ = e15346 := (congrArg₂ Expr.smartAdd derivative_1247_16 derivative_1256_16).trans (by with_unfolding_all rfl)

theorem derivative_1258_16 : e1258.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1255_16) (congrArg (Expr.smartMul e1255) derivative_121_16)).trans (by with_unfolding_all rfl)

theorem derivative_1259_16 : e1259.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1258_16 derivative_1258_16).trans (by with_unfolding_all rfl)

theorem derivative_1260_16 : e1260.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e250) derivative_1259_16) (congrArg (Expr.smartMul e1259) derivative_250_16)).trans (by with_unfolding_all rfl)

theorem derivative_1261_16 : e1261.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1260_16) (congrArg (Expr.smartMul e1260) derivative_248_16)).trans (by with_unfolding_all rfl)

theorem derivative_1262_16 : e1262.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1261_16) (congrArg (Expr.smartMul e1261) derivative_121_16)).trans (by with_unfolding_all rfl)

theorem derivative_1263_16 : e1263.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1255_16) (congrArg (Expr.smartMul e1255) derivative_147_16)).trans (by with_unfolding_all rfl)

theorem derivative_1264_16 : e1264.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_16 derivative_1263_16).trans (by with_unfolding_all rfl)

theorem derivative_1265_16 : e1265.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1264_16) (congrArg (Expr.smartMul e1264) derivative_148_16)).trans (by with_unfolding_all rfl)

theorem derivative_1266_16 : e1266.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1265_16 derivative_1265_16).trans (by with_unfolding_all rfl)

theorem derivative_1267_16 : e1267.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1266_16).trans (by with_unfolding_all rfl)

theorem derivative_1268_16 : e1268.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1267_16) (congrArg (Expr.smartMul e1267) derivative_245_16)).trans (by with_unfolding_all rfl)

theorem derivative_1269_16 : e1269.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1268_16) (congrArg (Expr.smartMul e1268) derivative_243_16)).trans (by with_unfolding_all rfl)

theorem derivative_1270_16 : e1270.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1269_16) (congrArg (Expr.smartMul e1269) derivative_183_16)).trans (by with_unfolding_all rfl)

theorem derivative_1271_16 : e1271.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1264_16) (congrArg (Expr.smartMul e1264) derivative_67_16)).trans (by with_unfolding_all rfl)

theorem derivative_1272_16 : e1272.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1271_16) (congrArg (Expr.smartMul e1271) derivative_184_16)).trans (by with_unfolding_all rfl)

theorem derivative_1273_16 : e1273.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1270_16 derivative_1272_16).trans (by with_unfolding_all rfl)

theorem derivative_1274_16 : e1274.diff ⟨16, by decide⟩ = e15346 := (congrArg₂ Expr.smartAdd derivative_1257_16 derivative_1273_16).trans (by with_unfolding_all rfl)

theorem derivative_1275_16 : e1275.diff ⟨16, by decide⟩ = e15347 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1274_16) (congrArg (Expr.smartMul e1274) derivative_182_16)).trans (by with_unfolding_all rfl)

theorem derivative_1276_16 : e1276.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1268_16) (congrArg (Expr.smartMul e1268) derivative_158_16)).trans (by with_unfolding_all rfl)

theorem derivative_1277_16 : e1277.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1264_16) (congrArg (Expr.smartMul e1264) derivative_143_16)).trans (by with_unfolding_all rfl)

theorem derivative_1278_16 : e1278.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1277_16).trans (by with_unfolding_all rfl)

theorem derivative_1279_16 : e1279.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1276_16 derivative_1278_16).trans (by with_unfolding_all rfl)

theorem derivative_1280_16 : e1280.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1279_16) (congrArg (Expr.smartMul e1279) derivative_168_16)).trans (by with_unfolding_all rfl)

theorem derivative_1281_16 : e1281.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1264_16) (congrArg (Expr.smartMul e1264) derivative_158_16)).trans (by with_unfolding_all rfl)

theorem derivative_1282_16 : e1282.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1268_16) (congrArg (Expr.smartMul e1268) derivative_143_16)).trans (by with_unfolding_all rfl)

theorem derivative_1283_16 : e1283.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1281_16 derivative_1282_16).trans (by with_unfolding_all rfl)

theorem derivative_1284_16 : e1284.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1283_16) (congrArg (Expr.smartMul e1283) derivative_161_16)).trans (by with_unfolding_all rfl)

theorem derivative_1285_16 : e1285.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1284_16 derivative_1284_16).trans (by with_unfolding_all rfl)

theorem derivative_1286_16 : e1286.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1285_16).trans (by with_unfolding_all rfl)

theorem derivative_1287_16 : e1287.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1286_16) (congrArg (Expr.smartMul e1286) derivative_260_16)).trans (by with_unfolding_all rfl)

theorem derivative_1288_16 : e1288.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1287_16) (congrArg (Expr.smartMul e1287) derivative_158_16)).trans (by with_unfolding_all rfl)

theorem derivative_1289_16 : e1289.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1283_16) (congrArg (Expr.smartMul e1283) derivative_143_16)).trans (by with_unfolding_all rfl)

theorem derivative_1290_16 : e1290.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1288_16 derivative_1289_16).trans (by with_unfolding_all rfl)

theorem derivative_1291_16 : e1291.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1290_16) (congrArg (Expr.smartMul e1290) derivative_172_16)).trans (by with_unfolding_all rfl)

theorem derivative_1292_16 : e1292.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1280_16 derivative_1291_16).trans (by with_unfolding_all rfl)

theorem derivative_1293_16 : e1293.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1292_16) (congrArg (Expr.smartMul e1292) derivative_253_16)).trans (by with_unfolding_all rfl)

theorem derivative_1294_16 : e1294.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1293_16) (congrArg (Expr.smartMul e1293) derivative_179_16)).trans (by with_unfolding_all rfl)

theorem derivative_1295_16 : e1295.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1287_16) (congrArg (Expr.smartMul e1287) derivative_154_16)).trans (by with_unfolding_all rfl)

theorem derivative_1296_16 : e1296.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1268_16) (congrArg (Expr.smartMul e1268) derivative_165_16)).trans (by with_unfolding_all rfl)

theorem derivative_1297_16 : e1297.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1295_16 derivative_1296_16).trans (by with_unfolding_all rfl)

theorem derivative_1298_16 : e1298.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1297_16) (congrArg (Expr.smartMul e1297) derivative_181_16)).trans (by with_unfolding_all rfl)

theorem derivative_1299_16 : e1299.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1294_16 derivative_1298_16).trans (by with_unfolding_all rfl)

theorem derivative_1300_16 : e1300.diff ⟨16, by decide⟩ = e15348 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1299_16) (congrArg (Expr.smartMul e1299) derivative_186_16)).trans (by with_unfolding_all rfl)

theorem derivative_1301_16 : e1301.diff ⟨16, by decide⟩ = e15349 := (congrArg₂ Expr.smartAdd derivative_1275_16 derivative_1300_16).trans (by with_unfolding_all rfl)

theorem derivative_1302_16 : e1302.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1290_16) (congrArg (Expr.smartMul e1290) derivative_263_16)).trans (by with_unfolding_all rfl)

theorem derivative_1303_16 : e1303.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1302_16) (congrArg (Expr.smartMul e1302) derivative_176_16)).trans (by with_unfolding_all rfl)

theorem derivative_1304_16 : e1304.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1283_16) (congrArg (Expr.smartMul e1283) derivative_158_16)).trans (by with_unfolding_all rfl)

theorem derivative_1305_16 : e1305.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1287_16) (congrArg (Expr.smartMul e1287) derivative_143_16)).trans (by with_unfolding_all rfl)

theorem derivative_1306_16 : e1306.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1305_16).trans (by with_unfolding_all rfl)

theorem derivative_1307_16 : e1307.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1304_16 derivative_1306_16).trans (by with_unfolding_all rfl)

theorem derivative_1308_16 : e1308.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1307_16) (congrArg (Expr.smartMul e1307) derivative_177_16)).trans (by with_unfolding_all rfl)

theorem derivative_1309_16 : e1309.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1303_16 derivative_1308_16).trans (by with_unfolding_all rfl)

theorem derivative_1310_16 : e1310.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1309_16) (congrArg (Expr.smartMul e1309) derivative_188_16)).trans (by with_unfolding_all rfl)

theorem derivative_1311_16 : e1311.diff ⟨16, by decide⟩ = e15349 := (congrArg₂ Expr.smartAdd derivative_1301_16 derivative_1310_16).trans (by with_unfolding_all rfl)

theorem derivative_194_17 : e194.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_17).trans (by with_unfolding_all rfl)

theorem derivative_1143_17 : e1143.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_17) (congrArg (Expr.smartMul e2) derivative_194_17)).trans (by with_unfolding_all rfl)

theorem derivative_191_17 : e191.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_17) (congrArg (Expr.smartMul e6) derivative_6_17)).trans (by with_unfolding_all rfl)

theorem derivative_192_17 : e192.diff ⟨17, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_17).trans (by with_unfolding_all rfl)

theorem derivative_193_17 : e193.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_17).trans (by with_unfolding_all rfl)

theorem derivative_1144_17 : e1144.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1143_17) (congrArg (Expr.smartMul e1143) derivative_193_17)).trans (by with_unfolding_all rfl)

theorem derivative_1145_17 : e1145.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1144_17) (congrArg (Expr.smartMul e1144) derivative_5_17)).trans (by with_unfolding_all rfl)

theorem derivative_1146_17 : e1146.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_17) (congrArg (Expr.smartMul e2) derivative_6_17)).trans (by with_unfolding_all rfl)

theorem derivative_1147_17 : e1147.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1146_17) (congrArg (Expr.smartMul e1146) derivative_7_17)).trans (by with_unfolding_all rfl)

theorem derivative_1148_17 : e1148.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1145_17 derivative_1147_17).trans (by with_unfolding_all rfl)

theorem derivative_1149_17 : e1149.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1148_17) (congrArg (Expr.smartMul e1148) derivative_10_17)).trans (by with_unfolding_all rfl)

theorem derivative_1150_17 : e1150.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1148_17) (congrArg (Expr.smartMul e1148) derivative_8_17)).trans (by with_unfolding_all rfl)

theorem derivative_1151_17 : e1151.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1150_17 derivative_1150_17).trans (by with_unfolding_all rfl)

theorem derivative_203_17 : e203.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_17) (congrArg (Expr.smartMul e30) derivative_13_17)).trans (by with_unfolding_all rfl)

theorem derivative_204_17 : e204.diff ⟨17, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_17).trans (by with_unfolding_all rfl)

theorem derivative_1152_17 : e1152.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1151_17) (congrArg (Expr.smartMul e1151) derivative_204_17)).trans (by with_unfolding_all rfl)

theorem derivative_200_17 : e200.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_17) (congrArg (Expr.smartMul e30) derivative_30_17)).trans (by with_unfolding_all rfl)

theorem derivative_201_17 : e201.diff ⟨17, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_17).trans (by with_unfolding_all rfl)

theorem derivative_202_17 : e202.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_17).trans (by with_unfolding_all rfl)

theorem derivative_1153_17 : e1153.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1152_17) (congrArg (Expr.smartMul e1152) derivative_202_17)).trans (by with_unfolding_all rfl)

theorem derivative_1154_17 : e1154.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1153_17) (congrArg (Expr.smartMul e1153) derivative_8_17)).trans (by with_unfolding_all rfl)

theorem derivative_1155_17 : e1155.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1148_17) (congrArg (Expr.smartMul e1148) derivative_31_17)).trans (by with_unfolding_all rfl)

theorem derivative_1156_17 : e1156.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_17 derivative_1155_17).trans (by with_unfolding_all rfl)

theorem derivative_1157_17 : e1157.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1156_17) (congrArg (Expr.smartMul e1156) derivative_32_17)).trans (by with_unfolding_all rfl)

theorem derivative_1158_17 : e1158.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1157_17 derivative_1157_17).trans (by with_unfolding_all rfl)

theorem derivative_1159_17 : e1159.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1158_17).trans (by with_unfolding_all rfl)

theorem derivative_1160_17 : e1160.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1159_17) (congrArg (Expr.smartMul e1159) derivative_199_17)).trans (by with_unfolding_all rfl)

theorem derivative_1161_17 : e1161.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1160_17) (congrArg (Expr.smartMul e1160) derivative_197_17)).trans (by with_unfolding_all rfl)

theorem derivative_1162_17 : e1162.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1161_17) (congrArg (Expr.smartMul e1161) derivative_68_17)).trans (by with_unfolding_all rfl)

theorem derivative_1163_17 : e1163.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1156_17) (congrArg (Expr.smartMul e1156) derivative_67_17)).trans (by with_unfolding_all rfl)

theorem derivative_1164_17 : e1164.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1163_17) (congrArg (Expr.smartMul e1163) derivative_69_17)).trans (by with_unfolding_all rfl)

theorem derivative_1165_17 : e1165.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1162_17 derivative_1164_17).trans (by with_unfolding_all rfl)

theorem derivative_1166_17 : e1166.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1149_17 derivative_1165_17).trans (by with_unfolding_all rfl)

theorem derivative_1167_17 : e1167.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1166_17) (congrArg (Expr.smartMul e1166) derivative_66_17)).trans (by with_unfolding_all rfl)

theorem derivative_1168_17 : e1168.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1160_17) (congrArg (Expr.smartMul e1160) derivative_42_17)).trans (by with_unfolding_all rfl)

theorem derivative_1169_17 : e1169.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1156_17) (congrArg (Expr.smartMul e1156) derivative_26_17)).trans (by with_unfolding_all rfl)

theorem derivative_1170_17 : e1170.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1169_17).trans (by with_unfolding_all rfl)

theorem derivative_1171_17 : e1171.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1168_17 derivative_1170_17).trans (by with_unfolding_all rfl)

theorem derivative_1172_17 : e1172.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1171_17) (congrArg (Expr.smartMul e1171) derivative_52_17)).trans (by with_unfolding_all rfl)

theorem derivative_1173_17 : e1173.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1156_17) (congrArg (Expr.smartMul e1156) derivative_42_17)).trans (by with_unfolding_all rfl)

theorem derivative_1174_17 : e1174.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1160_17) (congrArg (Expr.smartMul e1160) derivative_26_17)).trans (by with_unfolding_all rfl)

theorem derivative_1175_17 : e1175.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_17 derivative_1174_17).trans (by with_unfolding_all rfl)

theorem derivative_1176_17 : e1176.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1175_17) (congrArg (Expr.smartMul e1175) derivative_45_17)).trans (by with_unfolding_all rfl)

theorem derivative_1177_17 : e1177.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1176_17 derivative_1176_17).trans (by with_unfolding_all rfl)

theorem derivative_1178_17 : e1178.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1177_17).trans (by with_unfolding_all rfl)

theorem derivative_1179_17 : e1179.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e214) derivative_1178_17) (congrArg (Expr.smartMul e1178) derivative_214_17)).trans (by with_unfolding_all rfl)

theorem derivative_1180_17 : e1180.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1179_17) (congrArg (Expr.smartMul e1179) derivative_42_17)).trans (by with_unfolding_all rfl)

theorem derivative_1181_17 : e1181.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1175_17) (congrArg (Expr.smartMul e1175) derivative_26_17)).trans (by with_unfolding_all rfl)

theorem derivative_1182_17 : e1182.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1180_17 derivative_1181_17).trans (by with_unfolding_all rfl)

theorem derivative_1183_17 : e1183.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1182_17) (congrArg (Expr.smartMul e1182) derivative_56_17)).trans (by with_unfolding_all rfl)

theorem derivative_1184_17 : e1184.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1172_17 derivative_1183_17).trans (by with_unfolding_all rfl)

theorem derivative_1185_17 : e1185.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1184_17) (congrArg (Expr.smartMul e1184) derivative_207_17)).trans (by with_unfolding_all rfl)

theorem derivative_1186_17 : e1186.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1185_17) (congrArg (Expr.smartMul e1185) derivative_63_17)).trans (by with_unfolding_all rfl)

theorem derivative_1187_17 : e1187.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1179_17) (congrArg (Expr.smartMul e1179) derivative_38_17)).trans (by with_unfolding_all rfl)

theorem derivative_1188_17 : e1188.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1160_17) (congrArg (Expr.smartMul e1160) derivative_49_17)).trans (by with_unfolding_all rfl)

theorem derivative_1189_17 : e1189.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1187_17 derivative_1188_17).trans (by with_unfolding_all rfl)

theorem derivative_1190_17 : e1190.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1189_17) (congrArg (Expr.smartMul e1189) derivative_65_17)).trans (by with_unfolding_all rfl)

theorem derivative_1191_17 : e1191.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1186_17 derivative_1190_17).trans (by with_unfolding_all rfl)

theorem derivative_1192_17 : e1192.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1191_17) (congrArg (Expr.smartMul e1191) derivative_71_17)).trans (by with_unfolding_all rfl)

theorem derivative_1193_17 : e1193.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1167_17 derivative_1192_17).trans (by with_unfolding_all rfl)

theorem derivative_1194_17 : e1194.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e217) derivative_1182_17) (congrArg (Expr.smartMul e1182) derivative_217_17)).trans (by with_unfolding_all rfl)

theorem derivative_1195_17 : e1195.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1194_17) (congrArg (Expr.smartMul e1194) derivative_60_17)).trans (by with_unfolding_all rfl)

theorem derivative_1196_17 : e1196.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1175_17) (congrArg (Expr.smartMul e1175) derivative_42_17)).trans (by with_unfolding_all rfl)

theorem derivative_1197_17 : e1197.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1179_17) (congrArg (Expr.smartMul e1179) derivative_26_17)).trans (by with_unfolding_all rfl)

theorem derivative_1198_17 : e1198.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1197_17).trans (by with_unfolding_all rfl)

theorem derivative_1199_17 : e1199.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1196_17 derivative_1198_17).trans (by with_unfolding_all rfl)

theorem derivative_1200_17 : e1200.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1199_17) (congrArg (Expr.smartMul e1199) derivative_61_17)).trans (by with_unfolding_all rfl)

theorem derivative_1201_17 : e1201.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1195_17 derivative_1200_17).trans (by with_unfolding_all rfl)

theorem derivative_1202_17 : e1202.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1201_17) (congrArg (Expr.smartMul e1201) derivative_73_17)).trans (by with_unfolding_all rfl)

theorem derivative_1203_17 : e1203.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_17 derivative_1202_17).trans (by with_unfolding_all rfl)

theorem derivative_1204_17 : e1204.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1201_17) (congrArg (Expr.smartMul e1201) derivative_62_17)).trans (by with_unfolding_all rfl)

theorem derivative_1205_17 : e1205.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1204_17 derivative_1204_17).trans (by with_unfolding_all rfl)

theorem derivative_1206_17 : e1206.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1205_17) (congrArg (Expr.smartMul e1205) derivative_227_17)).trans (by with_unfolding_all rfl)

theorem derivative_1207_17 : e1207.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e225) derivative_1206_17) (congrArg (Expr.smartMul e1206) derivative_225_17)).trans (by with_unfolding_all rfl)

theorem derivative_1208_17 : e1208.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1207_17) (congrArg (Expr.smartMul e1207) derivative_62_17)).trans (by with_unfolding_all rfl)

theorem derivative_1209_17 : e1209.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1201_17) (congrArg (Expr.smartMul e1201) derivative_90_17)).trans (by with_unfolding_all rfl)

theorem derivative_1210_17 : e1210.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_17 derivative_1209_17).trans (by with_unfolding_all rfl)

theorem derivative_1211_17 : e1211.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1210_17) (congrArg (Expr.smartMul e1210) derivative_91_17)).trans (by with_unfolding_all rfl)

theorem derivative_1212_17 : e1212.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1211_17 derivative_1211_17).trans (by with_unfolding_all rfl)

theorem derivative_1213_17 : e1213.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1212_17).trans (by with_unfolding_all rfl)

theorem derivative_1214_17 : e1214.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e222) derivative_1213_17) (congrArg (Expr.smartMul e1213) derivative_222_17)).trans (by with_unfolding_all rfl)

theorem derivative_1215_17 : e1215.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e220) derivative_1214_17) (congrArg (Expr.smartMul e1214) derivative_220_17)).trans (by with_unfolding_all rfl)

theorem derivative_1216_17 : e1216.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1215_17) (congrArg (Expr.smartMul e1215) derivative_126_17)).trans (by with_unfolding_all rfl)

theorem derivative_1217_17 : e1217.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1210_17) (congrArg (Expr.smartMul e1210) derivative_67_17)).trans (by with_unfolding_all rfl)

theorem derivative_1218_17 : e1218.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1217_17) (congrArg (Expr.smartMul e1217) derivative_127_17)).trans (by with_unfolding_all rfl)

theorem derivative_1219_17 : e1219.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1216_17 derivative_1218_17).trans (by with_unfolding_all rfl)

theorem derivative_1220_17 : e1220.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1203_17 derivative_1219_17).trans (by with_unfolding_all rfl)

theorem derivative_1221_17 : e1221.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1220_17) (congrArg (Expr.smartMul e1220) derivative_125_17)).trans (by with_unfolding_all rfl)

theorem derivative_1222_17 : e1222.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1214_17) (congrArg (Expr.smartMul e1214) derivative_101_17)).trans (by with_unfolding_all rfl)

theorem derivative_1223_17 : e1223.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1210_17) (congrArg (Expr.smartMul e1210) derivative_86_17)).trans (by with_unfolding_all rfl)

theorem derivative_1224_17 : e1224.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1223_17).trans (by with_unfolding_all rfl)

theorem derivative_1225_17 : e1225.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1222_17 derivative_1224_17).trans (by with_unfolding_all rfl)

theorem derivative_1226_17 : e1226.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1225_17) (congrArg (Expr.smartMul e1225) derivative_111_17)).trans (by with_unfolding_all rfl)

theorem derivative_1227_17 : e1227.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1210_17) (congrArg (Expr.smartMul e1210) derivative_101_17)).trans (by with_unfolding_all rfl)

theorem derivative_1228_17 : e1228.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1214_17) (congrArg (Expr.smartMul e1214) derivative_86_17)).trans (by with_unfolding_all rfl)

theorem derivative_1229_17 : e1229.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_17 derivative_1228_17).trans (by with_unfolding_all rfl)

theorem derivative_1230_17 : e1230.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1229_17) (congrArg (Expr.smartMul e1229) derivative_104_17)).trans (by with_unfolding_all rfl)

theorem derivative_1231_17 : e1231.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1230_17 derivative_1230_17).trans (by with_unfolding_all rfl)

theorem derivative_1232_17 : e1232.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1231_17).trans (by with_unfolding_all rfl)

theorem derivative_1233_17 : e1233.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e237) derivative_1232_17) (congrArg (Expr.smartMul e1232) derivative_237_17)).trans (by with_unfolding_all rfl)

theorem derivative_1234_17 : e1234.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1233_17) (congrArg (Expr.smartMul e1233) derivative_101_17)).trans (by with_unfolding_all rfl)

theorem derivative_1235_17 : e1235.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1229_17) (congrArg (Expr.smartMul e1229) derivative_86_17)).trans (by with_unfolding_all rfl)

theorem derivative_1236_17 : e1236.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1234_17 derivative_1235_17).trans (by with_unfolding_all rfl)

theorem derivative_1237_17 : e1237.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1236_17) (congrArg (Expr.smartMul e1236) derivative_115_17)).trans (by with_unfolding_all rfl)

theorem derivative_1238_17 : e1238.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1226_17 derivative_1237_17).trans (by with_unfolding_all rfl)

theorem derivative_1239_17 : e1239.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e230) derivative_1238_17) (congrArg (Expr.smartMul e1238) derivative_230_17)).trans (by with_unfolding_all rfl)

theorem derivative_1240_17 : e1240.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1239_17) (congrArg (Expr.smartMul e1239) derivative_122_17)).trans (by with_unfolding_all rfl)

theorem derivative_1241_17 : e1241.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1233_17) (congrArg (Expr.smartMul e1233) derivative_97_17)).trans (by with_unfolding_all rfl)

theorem derivative_1242_17 : e1242.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1214_17) (congrArg (Expr.smartMul e1214) derivative_108_17)).trans (by with_unfolding_all rfl)

theorem derivative_1243_17 : e1243.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1241_17 derivative_1242_17).trans (by with_unfolding_all rfl)

theorem derivative_1244_17 : e1244.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1243_17) (congrArg (Expr.smartMul e1243) derivative_124_17)).trans (by with_unfolding_all rfl)

theorem derivative_1245_17 : e1245.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1240_17 derivative_1244_17).trans (by with_unfolding_all rfl)

theorem derivative_1246_17 : e1246.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1245_17) (congrArg (Expr.smartMul e1245) derivative_129_17)).trans (by with_unfolding_all rfl)

theorem derivative_1247_17 : e1247.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1221_17 derivative_1246_17).trans (by with_unfolding_all rfl)

theorem derivative_1248_17 : e1248.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e240) derivative_1236_17) (congrArg (Expr.smartMul e1236) derivative_240_17)).trans (by with_unfolding_all rfl)

theorem derivative_1249_17 : e1249.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1248_17) (congrArg (Expr.smartMul e1248) derivative_119_17)).trans (by with_unfolding_all rfl)

theorem derivative_1250_17 : e1250.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1229_17) (congrArg (Expr.smartMul e1229) derivative_101_17)).trans (by with_unfolding_all rfl)

theorem derivative_1251_17 : e1251.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1233_17) (congrArg (Expr.smartMul e1233) derivative_86_17)).trans (by with_unfolding_all rfl)

theorem derivative_1252_17 : e1252.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1251_17).trans (by with_unfolding_all rfl)

theorem derivative_1253_17 : e1253.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1250_17 derivative_1252_17).trans (by with_unfolding_all rfl)

theorem derivative_1254_17 : e1254.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1253_17) (congrArg (Expr.smartMul e1253) derivative_120_17)).trans (by with_unfolding_all rfl)

theorem derivative_1255_17 : e1255.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1249_17 derivative_1254_17).trans (by with_unfolding_all rfl)

theorem derivative_1256_17 : e1256.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1255_17) (congrArg (Expr.smartMul e1255) derivative_73_17)).trans (by with_unfolding_all rfl)

theorem derivative_1257_17 : e1257.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_17 derivative_1256_17).trans (by with_unfolding_all rfl)

theorem derivative_1258_17 : e1258.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1255_17) (congrArg (Expr.smartMul e1255) derivative_121_17)).trans (by with_unfolding_all rfl)

theorem derivative_1259_17 : e1259.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1258_17 derivative_1258_17).trans (by with_unfolding_all rfl)

theorem derivative_1260_17 : e1260.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e250) derivative_1259_17) (congrArg (Expr.smartMul e1259) derivative_250_17)).trans (by with_unfolding_all rfl)

theorem derivative_1261_17 : e1261.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1260_17) (congrArg (Expr.smartMul e1260) derivative_248_17)).trans (by with_unfolding_all rfl)

theorem derivative_1262_17 : e1262.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1261_17) (congrArg (Expr.smartMul e1261) derivative_121_17)).trans (by with_unfolding_all rfl)

theorem derivative_1263_17 : e1263.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1255_17) (congrArg (Expr.smartMul e1255) derivative_147_17)).trans (by with_unfolding_all rfl)

theorem derivative_1264_17 : e1264.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_17 derivative_1263_17).trans (by with_unfolding_all rfl)

theorem derivative_1265_17 : e1265.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1264_17) (congrArg (Expr.smartMul e1264) derivative_148_17)).trans (by with_unfolding_all rfl)

theorem derivative_1266_17 : e1266.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1265_17 derivative_1265_17).trans (by with_unfolding_all rfl)

theorem derivative_1267_17 : e1267.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1266_17).trans (by with_unfolding_all rfl)

theorem derivative_1268_17 : e1268.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e245) derivative_1267_17) (congrArg (Expr.smartMul e1267) derivative_245_17)).trans (by with_unfolding_all rfl)

theorem derivative_1269_17 : e1269.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1268_17) (congrArg (Expr.smartMul e1268) derivative_243_17)).trans (by with_unfolding_all rfl)

theorem derivative_1270_17 : e1270.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1269_17) (congrArg (Expr.smartMul e1269) derivative_183_17)).trans (by with_unfolding_all rfl)

theorem derivative_1271_17 : e1271.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1264_17) (congrArg (Expr.smartMul e1264) derivative_67_17)).trans (by with_unfolding_all rfl)

theorem derivative_1272_17 : e1272.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1271_17) (congrArg (Expr.smartMul e1271) derivative_184_17)).trans (by with_unfolding_all rfl)

theorem derivative_1273_17 : e1273.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1270_17 derivative_1272_17).trans (by with_unfolding_all rfl)

theorem derivative_1274_17 : e1274.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1257_17 derivative_1273_17).trans (by with_unfolding_all rfl)

theorem derivative_1275_17 : e1275.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1274_17) (congrArg (Expr.smartMul e1274) derivative_182_17)).trans (by with_unfolding_all rfl)

theorem derivative_1276_17 : e1276.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1268_17) (congrArg (Expr.smartMul e1268) derivative_158_17)).trans (by with_unfolding_all rfl)

theorem derivative_1277_17 : e1277.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1264_17) (congrArg (Expr.smartMul e1264) derivative_143_17)).trans (by with_unfolding_all rfl)

theorem derivative_1278_17 : e1278.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1277_17).trans (by with_unfolding_all rfl)

theorem derivative_1279_17 : e1279.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1276_17 derivative_1278_17).trans (by with_unfolding_all rfl)

theorem derivative_1280_17 : e1280.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1279_17) (congrArg (Expr.smartMul e1279) derivative_168_17)).trans (by with_unfolding_all rfl)

theorem derivative_1281_17 : e1281.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1264_17) (congrArg (Expr.smartMul e1264) derivative_158_17)).trans (by with_unfolding_all rfl)

theorem derivative_1282_17 : e1282.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1268_17) (congrArg (Expr.smartMul e1268) derivative_143_17)).trans (by with_unfolding_all rfl)

theorem derivative_1283_17 : e1283.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1281_17 derivative_1282_17).trans (by with_unfolding_all rfl)

theorem derivative_1284_17 : e1284.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1283_17) (congrArg (Expr.smartMul e1283) derivative_161_17)).trans (by with_unfolding_all rfl)

theorem derivative_1285_17 : e1285.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1284_17 derivative_1284_17).trans (by with_unfolding_all rfl)

theorem derivative_1286_17 : e1286.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1285_17).trans (by with_unfolding_all rfl)

theorem derivative_1287_17 : e1287.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1286_17) (congrArg (Expr.smartMul e1286) derivative_260_17)).trans (by with_unfolding_all rfl)

theorem derivative_1288_17 : e1288.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1287_17) (congrArg (Expr.smartMul e1287) derivative_158_17)).trans (by with_unfolding_all rfl)

theorem derivative_1289_17 : e1289.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1283_17) (congrArg (Expr.smartMul e1283) derivative_143_17)).trans (by with_unfolding_all rfl)

theorem derivative_1290_17 : e1290.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1288_17 derivative_1289_17).trans (by with_unfolding_all rfl)

theorem derivative_1291_17 : e1291.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1290_17) (congrArg (Expr.smartMul e1290) derivative_172_17)).trans (by with_unfolding_all rfl)

theorem derivative_1292_17 : e1292.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1280_17 derivative_1291_17).trans (by with_unfolding_all rfl)

theorem derivative_1293_17 : e1293.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e253) derivative_1292_17) (congrArg (Expr.smartMul e1292) derivative_253_17)).trans (by with_unfolding_all rfl)

theorem derivative_1294_17 : e1294.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1293_17) (congrArg (Expr.smartMul e1293) derivative_179_17)).trans (by with_unfolding_all rfl)

theorem derivative_1295_17 : e1295.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1287_17) (congrArg (Expr.smartMul e1287) derivative_154_17)).trans (by with_unfolding_all rfl)

theorem derivative_1296_17 : e1296.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1268_17) (congrArg (Expr.smartMul e1268) derivative_165_17)).trans (by with_unfolding_all rfl)

theorem derivative_1297_17 : e1297.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1295_17 derivative_1296_17).trans (by with_unfolding_all rfl)

theorem derivative_1298_17 : e1298.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1297_17) (congrArg (Expr.smartMul e1297) derivative_181_17)).trans (by with_unfolding_all rfl)

theorem derivative_1299_17 : e1299.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1294_17 derivative_1298_17).trans (by with_unfolding_all rfl)

theorem derivative_1300_17 : e1300.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1299_17) (congrArg (Expr.smartMul e1299) derivative_186_17)).trans (by with_unfolding_all rfl)

theorem derivative_1301_17 : e1301.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1275_17 derivative_1300_17).trans (by with_unfolding_all rfl)

theorem derivative_1302_17 : e1302.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e263) derivative_1290_17) (congrArg (Expr.smartMul e1290) derivative_263_17)).trans (by with_unfolding_all rfl)

theorem derivative_1303_17 : e1303.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1302_17) (congrArg (Expr.smartMul e1302) derivative_176_17)).trans (by with_unfolding_all rfl)

theorem derivative_1304_17 : e1304.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1283_17) (congrArg (Expr.smartMul e1283) derivative_158_17)).trans (by with_unfolding_all rfl)

theorem derivative_1305_17 : e1305.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1287_17) (congrArg (Expr.smartMul e1287) derivative_143_17)).trans (by with_unfolding_all rfl)

theorem derivative_1306_17 : e1306.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1305_17).trans (by with_unfolding_all rfl)

theorem derivative_1307_17 : e1307.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1304_17 derivative_1306_17).trans (by with_unfolding_all rfl)

theorem derivative_1308_17 : e1308.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1307_17) (congrArg (Expr.smartMul e1307) derivative_177_17)).trans (by with_unfolding_all rfl)

theorem derivative_1309_17 : e1309.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1303_17 derivative_1308_17).trans (by with_unfolding_all rfl)

theorem derivative_1310_17 : e1310.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1309_17) (congrArg (Expr.smartMul e1309) derivative_188_17)).trans (by with_unfolding_all rfl)

theorem derivative_1311_17 : e1311.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1301_17 derivative_1310_17).trans (by with_unfolding_all rfl)

theorem derivative_1312_0 : e1312.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_0) (congrArg (Expr.smartMul e66) derivative_125_0)).trans (by with_unfolding_all rfl)

theorem derivative_1313_0 : e1313.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1312_0) (congrArg (Expr.smartMul e1312) derivative_182_0)).trans (by with_unfolding_all rfl)

theorem derivative_1312_1 : e1312.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_1) (congrArg (Expr.smartMul e66) derivative_125_1)).trans (by with_unfolding_all rfl)

theorem derivative_1313_1 : e1313.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1312_1) (congrArg (Expr.smartMul e1312) derivative_182_1)).trans (by with_unfolding_all rfl)

theorem derivative_1312_2 : e1312.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_2) (congrArg (Expr.smartMul e66) derivative_125_2)).trans (by with_unfolding_all rfl)

theorem derivative_1313_2 : e1313.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1312_2) (congrArg (Expr.smartMul e1312) derivative_182_2)).trans (by with_unfolding_all rfl)

theorem derivative_1312_3 : e1312.diff ⟨3, by decide⟩ = e15351 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_3) (congrArg (Expr.smartMul e66) derivative_125_3)).trans (by with_unfolding_all rfl)

theorem derivative_1313_3 : e1313.diff ⟨3, by decide⟩ = e15354 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1312_3) (congrArg (Expr.smartMul e1312) derivative_182_3)).trans (by with_unfolding_all rfl)

theorem derivative_1312_4 : e1312.diff ⟨4, by decide⟩ = e15355 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_4) (congrArg (Expr.smartMul e66) derivative_125_4)).trans (by with_unfolding_all rfl)

theorem derivative_1313_4 : e1313.diff ⟨4, by decide⟩ = e15358 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1312_4) (congrArg (Expr.smartMul e1312) derivative_182_4)).trans (by with_unfolding_all rfl)

theorem derivative_1312_5 : e1312.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_5) (congrArg (Expr.smartMul e66) derivative_125_5)).trans (by with_unfolding_all rfl)

theorem derivative_1313_5 : e1313.diff ⟨5, by decide⟩ = e15359 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1312_5) (congrArg (Expr.smartMul e1312) derivative_182_5)).trans (by with_unfolding_all rfl)

theorem derivative_1312_6 : e1312.diff ⟨6, by decide⟩ = e15361 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_6) (congrArg (Expr.smartMul e66) derivative_125_6)).trans (by with_unfolding_all rfl)

theorem derivative_1313_6 : e1313.diff ⟨6, by decide⟩ = e15364 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1312_6) (congrArg (Expr.smartMul e1312) derivative_182_6)).trans (by with_unfolding_all rfl)

theorem derivative_1312_7 : e1312.diff ⟨7, by decide⟩ = e15365 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_7) (congrArg (Expr.smartMul e66) derivative_125_7)).trans (by with_unfolding_all rfl)

theorem derivative_1313_7 : e1313.diff ⟨7, by decide⟩ = e15368 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1312_7) (congrArg (Expr.smartMul e1312) derivative_182_7)).trans (by with_unfolding_all rfl)

theorem derivative_1312_8 : e1312.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_8) (congrArg (Expr.smartMul e66) derivative_125_8)).trans (by with_unfolding_all rfl)

theorem derivative_1313_8 : e1313.diff ⟨8, by decide⟩ = e15369 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1312_8) (congrArg (Expr.smartMul e1312) derivative_182_8)).trans (by with_unfolding_all rfl)

theorem derivative_1312_9 : e1312.diff ⟨9, by decide⟩ = e15371 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_9) (congrArg (Expr.smartMul e66) derivative_125_9)).trans (by with_unfolding_all rfl)

theorem derivative_1313_9 : e1313.diff ⟨9, by decide⟩ = e15374 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1312_9) (congrArg (Expr.smartMul e1312) derivative_182_9)).trans (by with_unfolding_all rfl)

theorem derivative_1312_10 : e1312.diff ⟨10, by decide⟩ = e15375 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_10) (congrArg (Expr.smartMul e66) derivative_125_10)).trans (by with_unfolding_all rfl)

theorem derivative_1313_10 : e1313.diff ⟨10, by decide⟩ = e15378 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1312_10) (congrArg (Expr.smartMul e1312) derivative_182_10)).trans (by with_unfolding_all rfl)

theorem derivative_1312_11 : e1312.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_11) (congrArg (Expr.smartMul e66) derivative_125_11)).trans (by with_unfolding_all rfl)

theorem derivative_1313_11 : e1313.diff ⟨11, by decide⟩ = e15379 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1312_11) (congrArg (Expr.smartMul e1312) derivative_182_11)).trans (by with_unfolding_all rfl)

theorem derivative_1312_12 : e1312.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_12) (congrArg (Expr.smartMul e66) derivative_125_12)).trans (by with_unfolding_all rfl)

theorem derivative_1313_12 : e1313.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1312_12) (congrArg (Expr.smartMul e1312) derivative_182_12)).trans (by with_unfolding_all rfl)

theorem derivative_1312_13 : e1312.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_13) (congrArg (Expr.smartMul e66) derivative_125_13)).trans (by with_unfolding_all rfl)

theorem derivative_1313_13 : e1313.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1312_13) (congrArg (Expr.smartMul e1312) derivative_182_13)).trans (by with_unfolding_all rfl)

theorem derivative_1312_14 : e1312.diff ⟨14, by decide⟩ = e15381 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_14) (congrArg (Expr.smartMul e66) derivative_125_14)).trans (by with_unfolding_all rfl)

theorem derivative_1313_14 : e1313.diff ⟨14, by decide⟩ = e15384 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1312_14) (congrArg (Expr.smartMul e1312) derivative_182_14)).trans (by with_unfolding_all rfl)

theorem derivative_1312_15 : e1312.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_15) (congrArg (Expr.smartMul e66) derivative_125_15)).trans (by with_unfolding_all rfl)

theorem derivative_1313_15 : e1313.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1312_15) (congrArg (Expr.smartMul e1312) derivative_182_15)).trans (by with_unfolding_all rfl)

theorem derivative_1312_16 : e1312.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_16) (congrArg (Expr.smartMul e66) derivative_125_16)).trans (by with_unfolding_all rfl)

theorem derivative_1313_16 : e1313.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1312_16) (congrArg (Expr.smartMul e1312) derivative_182_16)).trans (by with_unfolding_all rfl)

theorem derivative_1312_17 : e1312.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_17) (congrArg (Expr.smartMul e66) derivative_125_17)).trans (by with_unfolding_all rfl)

theorem derivative_1313_17 : e1313.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1312_17) (congrArg (Expr.smartMul e1312) derivative_182_17)).trans (by with_unfolding_all rfl)

theorem model_identity : e190 = Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩ := by with_unfolding_all rfl

theorem optical_enclosure : Certified box (Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩) b190 := by
  rw [← model_identity]; exact h190

theorem gradient_identity_0 : e190.diff ⟨0, by decide⟩ = e16 := derivative_190_0

theorem hessian_identity_0_0 : e16.diff ⟨0, by decide⟩ = e16 := derivative_16_0

theorem hessian_identity_0_1 : e16.diff ⟨1, by decide⟩ = e16 := derivative_16_1

theorem hessian_identity_0_2 : e16.diff ⟨2, by decide⟩ = e16 := derivative_16_2

theorem hessian_identity_0_3 : e16.diff ⟨3, by decide⟩ = e16 := derivative_16_3

theorem hessian_identity_0_4 : e16.diff ⟨4, by decide⟩ = e16 := derivative_16_4

theorem hessian_identity_0_5 : e16.diff ⟨5, by decide⟩ = e16 := derivative_16_5

theorem hessian_identity_0_6 : e16.diff ⟨6, by decide⟩ = e16 := derivative_16_6

theorem hessian_identity_0_7 : e16.diff ⟨7, by decide⟩ = e16 := derivative_16_7

theorem hessian_identity_0_8 : e16.diff ⟨8, by decide⟩ = e16 := derivative_16_8

theorem hessian_identity_0_9 : e16.diff ⟨9, by decide⟩ = e16 := derivative_16_9

theorem hessian_identity_0_10 : e16.diff ⟨10, by decide⟩ = e16 := derivative_16_10

theorem hessian_identity_0_11 : e16.diff ⟨11, by decide⟩ = e16 := derivative_16_11

theorem hessian_identity_0_12 : e16.diff ⟨12, by decide⟩ = e16 := derivative_16_12

theorem hessian_identity_0_13 : e16.diff ⟨13, by decide⟩ = e16 := derivative_16_13

theorem hessian_identity_0_14 : e16.diff ⟨14, by decide⟩ = e16 := derivative_16_14

theorem hessian_identity_0_15 : e16.diff ⟨15, by decide⟩ = e16 := derivative_16_15

theorem hessian_identity_0_16 : e16.diff ⟨16, by decide⟩ = e16 := derivative_16_16

theorem hessian_identity_0_17 : e16.diff ⟨17, by decide⟩ = e16 := derivative_16_17

theorem gradient_identity_1 : e190.diff ⟨1, by decide⟩ = e16 := derivative_190_1

theorem hessian_identity_1_0 : e16.diff ⟨0, by decide⟩ = e16 := derivative_16_0

theorem hessian_identity_1_1 : e16.diff ⟨1, by decide⟩ = e16 := derivative_16_1

theorem hessian_identity_1_2 : e16.diff ⟨2, by decide⟩ = e16 := derivative_16_2

theorem hessian_identity_1_3 : e16.diff ⟨3, by decide⟩ = e16 := derivative_16_3

theorem hessian_identity_1_4 : e16.diff ⟨4, by decide⟩ = e16 := derivative_16_4

theorem hessian_identity_1_5 : e16.diff ⟨5, by decide⟩ = e16 := derivative_16_5

theorem hessian_identity_1_6 : e16.diff ⟨6, by decide⟩ = e16 := derivative_16_6

theorem hessian_identity_1_7 : e16.diff ⟨7, by decide⟩ = e16 := derivative_16_7

theorem hessian_identity_1_8 : e16.diff ⟨8, by decide⟩ = e16 := derivative_16_8

theorem hessian_identity_1_9 : e16.diff ⟨9, by decide⟩ = e16 := derivative_16_9

theorem hessian_identity_1_10 : e16.diff ⟨10, by decide⟩ = e16 := derivative_16_10

theorem hessian_identity_1_11 : e16.diff ⟨11, by decide⟩ = e16 := derivative_16_11

theorem hessian_identity_1_12 : e16.diff ⟨12, by decide⟩ = e16 := derivative_16_12

theorem hessian_identity_1_13 : e16.diff ⟨13, by decide⟩ = e16 := derivative_16_13

theorem hessian_identity_1_14 : e16.diff ⟨14, by decide⟩ = e16 := derivative_16_14

theorem hessian_identity_1_15 : e16.diff ⟨15, by decide⟩ = e16 := derivative_16_15

theorem hessian_identity_1_16 : e16.diff ⟨16, by decide⟩ = e16 := derivative_16_16

theorem hessian_identity_1_17 : e16.diff ⟨17, by decide⟩ = e16 := derivative_16_17

theorem gradient_identity_2 : e190.diff ⟨2, by decide⟩ = e16 := derivative_190_2

theorem hessian_identity_2_0 : e16.diff ⟨0, by decide⟩ = e16 := derivative_16_0

theorem hessian_identity_2_1 : e16.diff ⟨1, by decide⟩ = e16 := derivative_16_1

theorem hessian_identity_2_2 : e16.diff ⟨2, by decide⟩ = e16 := derivative_16_2

theorem hessian_identity_2_3 : e16.diff ⟨3, by decide⟩ = e16 := derivative_16_3

theorem hessian_identity_2_4 : e16.diff ⟨4, by decide⟩ = e16 := derivative_16_4

theorem hessian_identity_2_5 : e16.diff ⟨5, by decide⟩ = e16 := derivative_16_5

theorem hessian_identity_2_6 : e16.diff ⟨6, by decide⟩ = e16 := derivative_16_6

theorem hessian_identity_2_7 : e16.diff ⟨7, by decide⟩ = e16 := derivative_16_7

theorem hessian_identity_2_8 : e16.diff ⟨8, by decide⟩ = e16 := derivative_16_8

theorem hessian_identity_2_9 : e16.diff ⟨9, by decide⟩ = e16 := derivative_16_9

theorem hessian_identity_2_10 : e16.diff ⟨10, by decide⟩ = e16 := derivative_16_10

theorem hessian_identity_2_11 : e16.diff ⟨11, by decide⟩ = e16 := derivative_16_11

theorem hessian_identity_2_12 : e16.diff ⟨12, by decide⟩ = e16 := derivative_16_12

theorem hessian_identity_2_13 : e16.diff ⟨13, by decide⟩ = e16 := derivative_16_13

theorem hessian_identity_2_14 : e16.diff ⟨14, by decide⟩ = e16 := derivative_16_14

theorem hessian_identity_2_15 : e16.diff ⟨15, by decide⟩ = e16 := derivative_16_15

theorem hessian_identity_2_16 : e16.diff ⟨16, by decide⟩ = e16 := derivative_16_16

theorem hessian_identity_2_17 : e16.diff ⟨17, by decide⟩ = e16 := derivative_16_17

theorem gradient_identity_3 : e190.diff ⟨3, by decide⟩ = e418 := derivative_190_3

theorem hessian_identity_3_0 : e418.diff ⟨0, by decide⟩ = e16 := derivative_418_0

theorem hessian_identity_3_1 : e418.diff ⟨1, by decide⟩ = e16 := derivative_418_1

theorem hessian_identity_3_2 : e418.diff ⟨2, by decide⟩ = e16 := derivative_418_2

theorem hessian_identity_3_3 : e418.diff ⟨3, by decide⟩ = e1716 := derivative_418_3

theorem hessian_identity_3_4 : e418.diff ⟨4, by decide⟩ = e1915 := derivative_418_4

theorem hessian_identity_3_5 : e418.diff ⟨5, by decide⟩ = e1990 := derivative_418_5

theorem hessian_identity_3_6 : e418.diff ⟨6, by decide⟩ = e2336 := derivative_418_6

theorem hessian_identity_3_7 : e418.diff ⟨7, by decide⟩ = e2535 := derivative_418_7

theorem hessian_identity_3_8 : e418.diff ⟨8, by decide⟩ = e2610 := derivative_418_8

theorem hessian_identity_3_9 : e418.diff ⟨9, by decide⟩ = e2928 := derivative_418_9

theorem hessian_identity_3_10 : e418.diff ⟨10, by decide⟩ = e3135 := derivative_418_10

theorem hessian_identity_3_11 : e418.diff ⟨11, by decide⟩ = e3218 := derivative_418_11

theorem hessian_identity_3_12 : e418.diff ⟨12, by decide⟩ = e416 := derivative_418_12

theorem hessian_identity_3_13 : e418.diff ⟨13, by decide⟩ = e3225 := derivative_418_13

theorem hessian_identity_3_14 : e418.diff ⟨14, by decide⟩ = e3548 := derivative_418_14

theorem hessian_identity_3_15 : e418.diff ⟨15, by decide⟩ = e16 := derivative_418_15

theorem hessian_identity_3_16 : e418.diff ⟨16, by decide⟩ = e3554 := derivative_418_16

theorem hessian_identity_3_17 : e418.diff ⟨17, by decide⟩ = e16 := derivative_418_17

theorem gradient_identity_4 : e190.diff ⟨4, by decide⟩ = e519 := derivative_190_4

theorem hessian_identity_4_0 : e519.diff ⟨0, by decide⟩ = e16 := derivative_519_0

theorem hessian_identity_4_1 : e519.diff ⟨1, by decide⟩ = e16 := derivative_519_1

theorem hessian_identity_4_2 : e519.diff ⟨2, by decide⟩ = e16 := derivative_519_2

theorem hessian_identity_4_3 : e519.diff ⟨3, by decide⟩ = e3725 := derivative_519_3

theorem hessian_identity_4_4 : e519.diff ⟨4, by decide⟩ = e3917 := derivative_519_4

theorem hessian_identity_4_5 : e519.diff ⟨5, by decide⟩ = e3982 := derivative_519_5

theorem hessian_identity_4_6 : e519.diff ⟨6, by decide⟩ = e4149 := derivative_519_6

theorem hessian_identity_4_7 : e519.diff ⟨7, by decide⟩ = e4339 := derivative_519_7

theorem hessian_identity_4_8 : e519.diff ⟨8, by decide⟩ = e4404 := derivative_519_8

theorem hessian_identity_4_9 : e519.diff ⟨9, by decide⟩ = e4571 := derivative_519_9

theorem hessian_identity_4_10 : e519.diff ⟨10, by decide⟩ = e4733 := derivative_519_10

theorem hessian_identity_4_11 : e519.diff ⟨11, by decide⟩ = e4800 := derivative_519_11

theorem hessian_identity_4_12 : e519.diff ⟨12, by decide⟩ = e517 := derivative_519_12

theorem hessian_identity_4_13 : e519.diff ⟨13, by decide⟩ = e4805 := derivative_519_13

theorem hessian_identity_4_14 : e519.diff ⟨14, by decide⟩ = e4972 := derivative_519_14

theorem hessian_identity_4_15 : e519.diff ⟨15, by decide⟩ = e16 := derivative_519_15

theorem hessian_identity_4_16 : e519.diff ⟨16, by decide⟩ = e4976 := derivative_519_16

theorem hessian_identity_4_17 : e519.diff ⟨17, by decide⟩ = e16 := derivative_519_17

theorem gradient_identity_5 : e190.diff ⟨5, by decide⟩ = e566 := derivative_190_5

theorem hessian_identity_5_0 : e566.diff ⟨0, by decide⟩ = e16 := derivative_566_0

theorem hessian_identity_5_1 : e566.diff ⟨1, by decide⟩ = e16 := derivative_566_1

theorem hessian_identity_5_2 : e566.diff ⟨2, by decide⟩ = e16 := derivative_566_2

theorem hessian_identity_5_3 : e566.diff ⟨3, by decide⟩ = e5045 := derivative_566_3

theorem hessian_identity_5_4 : e566.diff ⟨4, by decide⟩ = e5110 := derivative_566_4

theorem hessian_identity_5_5 : e566.diff ⟨5, by decide⟩ = e5200 := derivative_566_5

theorem hessian_identity_5_6 : e566.diff ⟨6, by decide⟩ = e5265 := derivative_566_6

theorem hessian_identity_5_7 : e566.diff ⟨7, by decide⟩ = e5330 := derivative_566_7

theorem hessian_identity_5_8 : e566.diff ⟨8, by decide⟩ = e5418 := derivative_566_8

theorem hessian_identity_5_9 : e566.diff ⟨9, by decide⟩ = e5483 := derivative_566_9

theorem hessian_identity_5_10 : e566.diff ⟨10, by decide⟩ = e5548 := derivative_566_10

theorem hessian_identity_5_11 : e566.diff ⟨11, by decide⟩ = e5608 := derivative_566_11

theorem hessian_identity_5_12 : e566.diff ⟨12, by decide⟩ = e564 := derivative_566_12

theorem hessian_identity_5_13 : e566.diff ⟨13, by decide⟩ = e5609 := derivative_566_13

theorem hessian_identity_5_14 : e566.diff ⟨14, by decide⟩ = e5674 := derivative_566_14

theorem hessian_identity_5_15 : e566.diff ⟨15, by decide⟩ = e16 := derivative_566_15

theorem hessian_identity_5_16 : e566.diff ⟨16, by decide⟩ = e5675 := derivative_566_16

theorem hessian_identity_5_17 : e566.diff ⟨17, by decide⟩ = e16 := derivative_566_17

theorem gradient_identity_6 : e190.diff ⟨6, by decide⟩ = e721 := derivative_190_6

theorem hessian_identity_6_0 : e721.diff ⟨0, by decide⟩ = e16 := derivative_721_0

theorem hessian_identity_6_1 : e721.diff ⟨1, by decide⟩ = e16 := derivative_721_1

theorem hessian_identity_6_2 : e721.diff ⟨2, by decide⟩ = e16 := derivative_721_2

theorem hessian_identity_6_3 : e721.diff ⟨3, by decide⟩ = e5965 := derivative_721_3

theorem hessian_identity_6_4 : e721.diff ⟨4, by decide⟩ = e6132 := derivative_721_4

theorem hessian_identity_6_5 : e721.diff ⟨5, by decide⟩ = e6197 := derivative_721_5

theorem hessian_identity_6_6 : e721.diff ⟨6, by decide⟩ = e6490 := derivative_721_6

theorem hessian_identity_6_7 : e721.diff ⟨7, by decide⟩ = e6657 := derivative_721_7

theorem hessian_identity_6_8 : e721.diff ⟨8, by decide⟩ = e6722 := derivative_721_8

theorem hessian_identity_6_9 : e721.diff ⟨9, by decide⟩ = e6986 := derivative_721_9

theorem hessian_identity_6_10 : e721.diff ⟨10, by decide⟩ = e7155 := derivative_721_10

theorem hessian_identity_6_11 : e721.diff ⟨11, by decide⟩ = e7222 := derivative_721_11

theorem hessian_identity_6_12 : e721.diff ⟨12, by decide⟩ = e719 := derivative_721_12

theorem hessian_identity_6_13 : e721.diff ⟨13, by decide⟩ = e7229 := derivative_721_13

theorem hessian_identity_6_14 : e721.diff ⟨14, by decide⟩ = e7498 := derivative_721_14

theorem hessian_identity_6_15 : e721.diff ⟨15, by decide⟩ = e16 := derivative_721_15

theorem hessian_identity_6_16 : e721.diff ⟨16, by decide⟩ = e7504 := derivative_721_16

theorem hessian_identity_6_17 : e721.diff ⟨17, by decide⟩ = e16 := derivative_721_17

theorem gradient_identity_7 : e190.diff ⟨7, by decide⟩ = e822 := derivative_190_7

theorem hessian_identity_7_0 : e822.diff ⟨0, by decide⟩ = e16 := derivative_822_0

theorem hessian_identity_7_1 : e822.diff ⟨1, by decide⟩ = e16 := derivative_822_1

theorem hessian_identity_7_2 : e822.diff ⟨2, by decide⟩ = e16 := derivative_822_2

theorem hessian_identity_7_3 : e822.diff ⟨3, by decide⟩ = e7671 := derivative_822_3

theorem hessian_identity_7_4 : e822.diff ⟨4, by decide⟩ = e7859 := derivative_822_4

theorem hessian_identity_7_5 : e822.diff ⟨5, by decide⟩ = e7924 := derivative_822_5

theorem hessian_identity_7_6 : e822.diff ⟨6, by decide⟩ = e8091 := derivative_822_6

theorem hessian_identity_7_7 : e822.diff ⟨7, by decide⟩ = e8282 := derivative_822_7

theorem hessian_identity_7_8 : e822.diff ⟨8, by decide⟩ = e8347 := derivative_822_8

theorem hessian_identity_7_9 : e822.diff ⟨9, by decide⟩ = e8514 := derivative_822_9

theorem hessian_identity_7_10 : e822.diff ⟨10, by decide⟩ = e8676 := derivative_822_10

theorem hessian_identity_7_11 : e822.diff ⟨11, by decide⟩ = e8743 := derivative_822_11

theorem hessian_identity_7_12 : e822.diff ⟨12, by decide⟩ = e820 := derivative_822_12

theorem hessian_identity_7_13 : e822.diff ⟨13, by decide⟩ = e8748 := derivative_822_13

theorem hessian_identity_7_14 : e822.diff ⟨14, by decide⟩ = e8915 := derivative_822_14

theorem hessian_identity_7_15 : e822.diff ⟨15, by decide⟩ = e16 := derivative_822_15

theorem hessian_identity_7_16 : e822.diff ⟨16, by decide⟩ = e8919 := derivative_822_16

theorem hessian_identity_7_17 : e822.diff ⟨17, by decide⟩ = e16 := derivative_822_17

theorem gradient_identity_8 : e190.diff ⟨8, by decide⟩ = e869 := derivative_190_8

theorem hessian_identity_8_0 : e869.diff ⟨0, by decide⟩ = e16 := derivative_869_0

theorem hessian_identity_8_1 : e869.diff ⟨1, by decide⟩ = e16 := derivative_869_1

theorem hessian_identity_8_2 : e869.diff ⟨2, by decide⟩ = e16 := derivative_869_2

theorem hessian_identity_8_3 : e869.diff ⟨3, by decide⟩ = e8984 := derivative_869_3

theorem hessian_identity_8_4 : e869.diff ⟨4, by decide⟩ = e9049 := derivative_869_4

theorem hessian_identity_8_5 : e869.diff ⟨5, by decide⟩ = e9135 := derivative_869_5

theorem hessian_identity_8_6 : e869.diff ⟨6, by decide⟩ = e9200 := derivative_869_6

theorem hessian_identity_8_7 : e869.diff ⟨7, by decide⟩ = e9265 := derivative_869_7

theorem hessian_identity_8_8 : e869.diff ⟨8, by decide⟩ = e9354 := derivative_869_8

theorem hessian_identity_8_9 : e869.diff ⟨9, by decide⟩ = e9419 := derivative_869_9

theorem hessian_identity_8_10 : e869.diff ⟨10, by decide⟩ = e9484 := derivative_869_10

theorem hessian_identity_8_11 : e869.diff ⟨11, by decide⟩ = e9544 := derivative_869_11

theorem hessian_identity_8_12 : e869.diff ⟨12, by decide⟩ = e867 := derivative_869_12

theorem hessian_identity_8_13 : e869.diff ⟨13, by decide⟩ = e9545 := derivative_869_13

theorem hessian_identity_8_14 : e869.diff ⟨14, by decide⟩ = e9610 := derivative_869_14

theorem hessian_identity_8_15 : e869.diff ⟨15, by decide⟩ = e16 := derivative_869_15

theorem hessian_identity_8_16 : e869.diff ⟨16, by decide⟩ = e9611 := derivative_869_16

theorem hessian_identity_8_17 : e869.diff ⟨17, by decide⟩ = e16 := derivative_869_17

theorem gradient_identity_9 : e190.diff ⟨9, by decide⟩ = e1013 := derivative_190_9

theorem hessian_identity_9_0 : e1013.diff ⟨0, by decide⟩ = e16 := derivative_1013_0

theorem hessian_identity_9_1 : e1013.diff ⟨1, by decide⟩ = e16 := derivative_1013_1

theorem hessian_identity_9_2 : e1013.diff ⟨2, by decide⟩ = e16 := derivative_1013_2

theorem hessian_identity_9_3 : e1013.diff ⟨3, by decide⟩ = e9881 := derivative_1013_3

theorem hessian_identity_9_4 : e1013.diff ⟨4, by decide⟩ = e10048 := derivative_1013_4

theorem hessian_identity_9_5 : e1013.diff ⟨5, by decide⟩ = e10113 := derivative_1013_5

theorem hessian_identity_9_6 : e1013.diff ⟨6, by decide⟩ = e10377 := derivative_1013_6

theorem hessian_identity_9_7 : e1013.diff ⟨7, by decide⟩ = e10544 := derivative_1013_7

theorem hessian_identity_9_8 : e1013.diff ⟨8, by decide⟩ = e10609 := derivative_1013_8

theorem hessian_identity_9_9 : e1013.diff ⟨9, by decide⟩ = e10887 := derivative_1013_9

theorem hessian_identity_9_10 : e1013.diff ⟨10, by decide⟩ = e11056 := derivative_1013_10

theorem hessian_identity_9_11 : e1013.diff ⟨11, by decide⟩ = e11123 := derivative_1013_11

theorem hessian_identity_9_12 : e1013.diff ⟨12, by decide⟩ = e1011 := derivative_1013_12

theorem hessian_identity_9_13 : e1013.diff ⟨13, by decide⟩ = e11130 := derivative_1013_13

theorem hessian_identity_9_14 : e1013.diff ⟨14, by decide⟩ = e11407 := derivative_1013_14

theorem hessian_identity_9_15 : e1013.diff ⟨15, by decide⟩ = e16 := derivative_1013_15

theorem hessian_identity_9_16 : e1013.diff ⟨16, by decide⟩ = e11413 := derivative_1013_16

theorem hessian_identity_9_17 : e1013.diff ⟨17, by decide⟩ = e16 := derivative_1013_17

theorem gradient_identity_10 : e190.diff ⟨10, by decide⟩ = e1103 := derivative_190_10

theorem hessian_identity_10_0 : e1103.diff ⟨0, by decide⟩ = e16 := derivative_1103_0

theorem hessian_identity_10_1 : e1103.diff ⟨1, by decide⟩ = e16 := derivative_1103_1

theorem hessian_identity_10_2 : e1103.diff ⟨2, by decide⟩ = e16 := derivative_1103_2

theorem hessian_identity_10_3 : e1103.diff ⟨3, by decide⟩ = e11582 := derivative_1103_3

theorem hessian_identity_10_4 : e1103.diff ⟨4, by decide⟩ = e11744 := derivative_1103_4

theorem hessian_identity_10_5 : e1103.diff ⟨5, by decide⟩ = e11809 := derivative_1103_5

theorem hessian_identity_10_6 : e1103.diff ⟨6, by decide⟩ = e11978 := derivative_1103_6

theorem hessian_identity_10_7 : e1103.diff ⟨7, by decide⟩ = e12140 := derivative_1103_7

theorem hessian_identity_10_8 : e1103.diff ⟨8, by decide⟩ = e12205 := derivative_1103_8

theorem hessian_identity_10_9 : e1103.diff ⟨9, by decide⟩ = e12374 := derivative_1103_9

theorem hessian_identity_10_10 : e1103.diff ⟨10, by decide⟩ = e12543 := derivative_1103_10

theorem hessian_identity_10_11 : e1103.diff ⟨11, by decide⟩ = e12610 := derivative_1103_11

theorem hessian_identity_10_12 : e1103.diff ⟨12, by decide⟩ = e1101 := derivative_1103_12

theorem hessian_identity_10_13 : e1103.diff ⟨13, by decide⟩ = e12615 := derivative_1103_13

theorem hessian_identity_10_14 : e1103.diff ⟨14, by decide⟩ = e12784 := derivative_1103_14

theorem hessian_identity_10_15 : e1103.diff ⟨15, by decide⟩ = e16 := derivative_1103_15

theorem hessian_identity_10_16 : e1103.diff ⟨16, by decide⟩ = e12788 := derivative_1103_16

theorem hessian_identity_10_17 : e1103.diff ⟨17, by decide⟩ = e16 := derivative_1103_17

theorem gradient_identity_11 : e190.diff ⟨11, by decide⟩ = e1139 := derivative_190_11

theorem hessian_identity_11_0 : e1139.diff ⟨0, by decide⟩ = e16 := derivative_1139_0

theorem hessian_identity_11_1 : e1139.diff ⟨1, by decide⟩ = e16 := derivative_1139_1

theorem hessian_identity_11_2 : e1139.diff ⟨2, by decide⟩ = e16 := derivative_1139_2

theorem hessian_identity_11_3 : e1139.diff ⟨3, by decide⟩ = e12855 := derivative_1139_3

theorem hessian_identity_11_4 : e1139.diff ⟨4, by decide⟩ = e12922 := derivative_1139_4

theorem hessian_identity_11_5 : e1139.diff ⟨5, by decide⟩ = e12982 := derivative_1139_5

theorem hessian_identity_11_6 : e1139.diff ⟨6, by decide⟩ = e13049 := derivative_1139_6

theorem hessian_identity_11_7 : e1139.diff ⟨7, by decide⟩ = e13116 := derivative_1139_7

theorem hessian_identity_11_8 : e1139.diff ⟨8, by decide⟩ = e13176 := derivative_1139_8

theorem hessian_identity_11_9 : e1139.diff ⟨9, by decide⟩ = e13243 := derivative_1139_9

theorem hessian_identity_11_10 : e1139.diff ⟨10, by decide⟩ = e13310 := derivative_1139_10

theorem hessian_identity_11_11 : e1139.diff ⟨11, by decide⟩ = e13377 := derivative_1139_11

theorem hessian_identity_11_12 : e1139.diff ⟨12, by decide⟩ = e1137 := derivative_1139_12

theorem hessian_identity_11_13 : e1139.diff ⟨13, by decide⟩ = e13378 := derivative_1139_13

theorem hessian_identity_11_14 : e1139.diff ⟨14, by decide⟩ = e13445 := derivative_1139_14

theorem hessian_identity_11_15 : e1139.diff ⟨15, by decide⟩ = e16 := derivative_1139_15

theorem hessian_identity_11_16 : e1139.diff ⟨16, by decide⟩ = e13446 := derivative_1139_16

theorem hessian_identity_11_17 : e1139.diff ⟨17, by decide⟩ = e16 := derivative_1139_17

theorem gradient_identity_12 : e190.diff ⟨12, by decide⟩ = e178 := derivative_190_12

theorem hessian_identity_12_0 : e178.diff ⟨0, by decide⟩ = e16 := derivative_178_0

theorem hessian_identity_12_1 : e178.diff ⟨1, by decide⟩ = e16 := derivative_178_1

theorem hessian_identity_12_2 : e178.diff ⟨2, by decide⟩ = e16 := derivative_178_2

theorem hessian_identity_12_3 : e178.diff ⟨3, by decide⟩ = e416 := derivative_178_3

theorem hessian_identity_12_4 : e178.diff ⟨4, by decide⟩ = e517 := derivative_178_4

theorem hessian_identity_12_5 : e178.diff ⟨5, by decide⟩ = e564 := derivative_178_5

theorem hessian_identity_12_6 : e178.diff ⟨6, by decide⟩ = e719 := derivative_178_6

theorem hessian_identity_12_7 : e178.diff ⟨7, by decide⟩ = e820 := derivative_178_7

theorem hessian_identity_12_8 : e178.diff ⟨8, by decide⟩ = e867 := derivative_178_8

theorem hessian_identity_12_9 : e178.diff ⟨9, by decide⟩ = e1011 := derivative_178_9

theorem hessian_identity_12_10 : e178.diff ⟨10, by decide⟩ = e1101 := derivative_178_10

theorem hessian_identity_12_11 : e178.diff ⟨11, by decide⟩ = e1137 := derivative_178_11

theorem hessian_identity_12_12 : e178.diff ⟨12, by decide⟩ = e16 := derivative_178_12

theorem hessian_identity_12_13 : e178.diff ⟨13, by decide⟩ = e16 := derivative_178_13

theorem hessian_identity_12_14 : e178.diff ⟨14, by decide⟩ = e1309 := derivative_178_14

theorem hessian_identity_12_15 : e178.diff ⟨15, by decide⟩ = e16 := derivative_178_15

theorem hessian_identity_12_16 : e178.diff ⟨16, by decide⟩ = e16 := derivative_178_16

theorem hessian_identity_12_17 : e178.diff ⟨17, by decide⟩ = e16 := derivative_178_17

theorem gradient_identity_13 : e190.diff ⟨13, by decide⟩ = e1142 := derivative_190_13

theorem hessian_identity_13_0 : e1142.diff ⟨0, by decide⟩ = e16 := derivative_1142_0

theorem hessian_identity_13_1 : e1142.diff ⟨1, by decide⟩ = e16 := derivative_1142_1

theorem hessian_identity_13_2 : e1142.diff ⟨2, by decide⟩ = e16 := derivative_1142_2

theorem hessian_identity_13_3 : e1142.diff ⟨3, by decide⟩ = e13452 := derivative_1142_3

theorem hessian_identity_13_4 : e1142.diff ⟨4, by decide⟩ = e13457 := derivative_1142_4

theorem hessian_identity_13_5 : e1142.diff ⟨5, by decide⟩ = e13458 := derivative_1142_5

theorem hessian_identity_13_6 : e1142.diff ⟨6, by decide⟩ = e13464 := derivative_1142_6

theorem hessian_identity_13_7 : e1142.diff ⟨7, by decide⟩ = e13469 := derivative_1142_7

theorem hessian_identity_13_8 : e1142.diff ⟨8, by decide⟩ = e13470 := derivative_1142_8

theorem hessian_identity_13_9 : e1142.diff ⟨9, by decide⟩ = e13476 := derivative_1142_9

theorem hessian_identity_13_10 : e1142.diff ⟨10, by decide⟩ = e13481 := derivative_1142_10

theorem hessian_identity_13_11 : e1142.diff ⟨11, by decide⟩ = e13482 := derivative_1142_11

theorem hessian_identity_13_12 : e1142.diff ⟨12, by decide⟩ = e16 := derivative_1142_12

theorem hessian_identity_13_13 : e1142.diff ⟨13, by decide⟩ = e16 := derivative_1142_13

theorem hessian_identity_13_14 : e1142.diff ⟨14, by decide⟩ = e13489 := derivative_1142_14

theorem hessian_identity_13_15 : e1142.diff ⟨15, by decide⟩ = e16 := derivative_1142_15

theorem hessian_identity_13_16 : e1142.diff ⟨16, by decide⟩ = e16 := derivative_1142_16

theorem hessian_identity_13_17 : e1142.diff ⟨17, by decide⟩ = e16 := derivative_1142_17

theorem gradient_identity_14 : e190.diff ⟨14, by decide⟩ = e1311 := derivative_190_14

theorem hessian_identity_14_0 : e1311.diff ⟨0, by decide⟩ = e16 := derivative_1311_0

theorem hessian_identity_14_1 : e1311.diff ⟨1, by decide⟩ = e16 := derivative_1311_1

theorem hessian_identity_14_2 : e1311.diff ⟨2, by decide⟩ = e16 := derivative_1311_2

theorem hessian_identity_14_3 : e1311.diff ⟨3, by decide⟩ = e13767 := derivative_1311_3

theorem hessian_identity_14_4 : e1311.diff ⟨4, by decide⟩ = e13934 := derivative_1311_4

theorem hessian_identity_14_5 : e1311.diff ⟨5, by decide⟩ = e13999 := derivative_1311_5

theorem hessian_identity_14_6 : e1311.diff ⟨6, by decide⟩ = e14268 := derivative_1311_6

theorem hessian_identity_14_7 : e1311.diff ⟨7, by decide⟩ = e14435 := derivative_1311_7

theorem hessian_identity_14_8 : e1311.diff ⟨8, by decide⟩ = e14500 := derivative_1311_8

theorem hessian_identity_14_9 : e1311.diff ⟨9, by decide⟩ = e14771 := derivative_1311_9

theorem hessian_identity_14_10 : e1311.diff ⟨10, by decide⟩ = e14940 := derivative_1311_10

theorem hessian_identity_14_11 : e1311.diff ⟨11, by decide⟩ = e15007 := derivative_1311_11

theorem hessian_identity_14_12 : e1311.diff ⟨12, by decide⟩ = e1309 := derivative_1311_12

theorem hessian_identity_14_13 : e1311.diff ⟨13, by decide⟩ = e15013 := derivative_1311_13

theorem hessian_identity_14_14 : e1311.diff ⟨14, by decide⟩ = e15343 := derivative_1311_14

theorem hessian_identity_14_15 : e1311.diff ⟨15, by decide⟩ = e16 := derivative_1311_15

theorem hessian_identity_14_16 : e1311.diff ⟨16, by decide⟩ = e15349 := derivative_1311_16

theorem hessian_identity_14_17 : e1311.diff ⟨17, by decide⟩ = e16 := derivative_1311_17

theorem gradient_identity_15 : e190.diff ⟨15, by decide⟩ = e16 := derivative_190_15

theorem hessian_identity_15_0 : e16.diff ⟨0, by decide⟩ = e16 := derivative_16_0

theorem hessian_identity_15_1 : e16.diff ⟨1, by decide⟩ = e16 := derivative_16_1

theorem hessian_identity_15_2 : e16.diff ⟨2, by decide⟩ = e16 := derivative_16_2

theorem hessian_identity_15_3 : e16.diff ⟨3, by decide⟩ = e16 := derivative_16_3

theorem hessian_identity_15_4 : e16.diff ⟨4, by decide⟩ = e16 := derivative_16_4

theorem hessian_identity_15_5 : e16.diff ⟨5, by decide⟩ = e16 := derivative_16_5

theorem hessian_identity_15_6 : e16.diff ⟨6, by decide⟩ = e16 := derivative_16_6

theorem hessian_identity_15_7 : e16.diff ⟨7, by decide⟩ = e16 := derivative_16_7

theorem hessian_identity_15_8 : e16.diff ⟨8, by decide⟩ = e16 := derivative_16_8

theorem hessian_identity_15_9 : e16.diff ⟨9, by decide⟩ = e16 := derivative_16_9

theorem hessian_identity_15_10 : e16.diff ⟨10, by decide⟩ = e16 := derivative_16_10

theorem hessian_identity_15_11 : e16.diff ⟨11, by decide⟩ = e16 := derivative_16_11

theorem hessian_identity_15_12 : e16.diff ⟨12, by decide⟩ = e16 := derivative_16_12

theorem hessian_identity_15_13 : e16.diff ⟨13, by decide⟩ = e16 := derivative_16_13

theorem hessian_identity_15_14 : e16.diff ⟨14, by decide⟩ = e16 := derivative_16_14

theorem hessian_identity_15_15 : e16.diff ⟨15, by decide⟩ = e16 := derivative_16_15

theorem hessian_identity_15_16 : e16.diff ⟨16, by decide⟩ = e16 := derivative_16_16

theorem hessian_identity_15_17 : e16.diff ⟨17, by decide⟩ = e16 := derivative_16_17

theorem gradient_identity_16 : e190.diff ⟨16, by decide⟩ = e1313 := derivative_190_16

theorem hessian_identity_16_0 : e1313.diff ⟨0, by decide⟩ = e16 := derivative_1313_0

theorem hessian_identity_16_1 : e1313.diff ⟨1, by decide⟩ = e16 := derivative_1313_1

theorem hessian_identity_16_2 : e1313.diff ⟨2, by decide⟩ = e16 := derivative_1313_2

theorem hessian_identity_16_3 : e1313.diff ⟨3, by decide⟩ = e15354 := derivative_1313_3

theorem hessian_identity_16_4 : e1313.diff ⟨4, by decide⟩ = e15358 := derivative_1313_4

theorem hessian_identity_16_5 : e1313.diff ⟨5, by decide⟩ = e15359 := derivative_1313_5

theorem hessian_identity_16_6 : e1313.diff ⟨6, by decide⟩ = e15364 := derivative_1313_6

theorem hessian_identity_16_7 : e1313.diff ⟨7, by decide⟩ = e15368 := derivative_1313_7

theorem hessian_identity_16_8 : e1313.diff ⟨8, by decide⟩ = e15369 := derivative_1313_8

theorem hessian_identity_16_9 : e1313.diff ⟨9, by decide⟩ = e15374 := derivative_1313_9

theorem hessian_identity_16_10 : e1313.diff ⟨10, by decide⟩ = e15378 := derivative_1313_10

theorem hessian_identity_16_11 : e1313.diff ⟨11, by decide⟩ = e15379 := derivative_1313_11

theorem hessian_identity_16_12 : e1313.diff ⟨12, by decide⟩ = e16 := derivative_1313_12

theorem hessian_identity_16_13 : e1313.diff ⟨13, by decide⟩ = e16 := derivative_1313_13

theorem hessian_identity_16_14 : e1313.diff ⟨14, by decide⟩ = e15384 := derivative_1313_14

theorem hessian_identity_16_15 : e1313.diff ⟨15, by decide⟩ = e16 := derivative_1313_15

theorem hessian_identity_16_16 : e1313.diff ⟨16, by decide⟩ = e16 := derivative_1313_16

theorem hessian_identity_16_17 : e1313.diff ⟨17, by decide⟩ = e16 := derivative_1313_17

theorem gradient_identity_17 : e190.diff ⟨17, by decide⟩ = e16 := derivative_190_17

theorem hessian_identity_17_0 : e16.diff ⟨0, by decide⟩ = e16 := derivative_16_0

theorem hessian_identity_17_1 : e16.diff ⟨1, by decide⟩ = e16 := derivative_16_1

theorem hessian_identity_17_2 : e16.diff ⟨2, by decide⟩ = e16 := derivative_16_2

theorem hessian_identity_17_3 : e16.diff ⟨3, by decide⟩ = e16 := derivative_16_3

theorem hessian_identity_17_4 : e16.diff ⟨4, by decide⟩ = e16 := derivative_16_4

theorem hessian_identity_17_5 : e16.diff ⟨5, by decide⟩ = e16 := derivative_16_5

theorem hessian_identity_17_6 : e16.diff ⟨6, by decide⟩ = e16 := derivative_16_6

theorem hessian_identity_17_7 : e16.diff ⟨7, by decide⟩ = e16 := derivative_16_7

theorem hessian_identity_17_8 : e16.diff ⟨8, by decide⟩ = e16 := derivative_16_8

theorem hessian_identity_17_9 : e16.diff ⟨9, by decide⟩ = e16 := derivative_16_9

theorem hessian_identity_17_10 : e16.diff ⟨10, by decide⟩ = e16 := derivative_16_10

theorem hessian_identity_17_11 : e16.diff ⟨11, by decide⟩ = e16 := derivative_16_11

theorem hessian_identity_17_12 : e16.diff ⟨12, by decide⟩ = e16 := derivative_16_12

theorem hessian_identity_17_13 : e16.diff ⟨13, by decide⟩ = e16 := derivative_16_13

theorem hessian_identity_17_14 : e16.diff ⟨14, by decide⟩ = e16 := derivative_16_14

theorem hessian_identity_17_15 : e16.diff ⟨15, by decide⟩ = e16 := derivative_16_15

theorem hessian_identity_17_16 : e16.diff ⟨16, by decide⟩ = e16 := derivative_16_16

theorem hessian_identity_17_17 : e16.diff ⟨17, by decide⟩ = e16 := derivative_16_17

def gradientBalls : Fin 18 → Ball := ![b16, b16, b16, b418, b519, b566, b721, b822, b869, b1013, b1103, b1139, b178, b1142, b1311, b16, b1313, b16]

theorem gradient_enclosures : ∀ j, Certified box ((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff j) (gradientBalls j) := by
  rw [← model_identity]
  intro j
  fin_cases j
  · rw [gradient_identity_0]; exact h16
  · rw [gradient_identity_1]; exact h16
  · rw [gradient_identity_2]; exact h16
  · rw [gradient_identity_3]; exact h418
  · rw [gradient_identity_4]; exact h519
  · rw [gradient_identity_5]; exact h566
  · rw [gradient_identity_6]; exact h721
  · rw [gradient_identity_7]; exact h822
  · rw [gradient_identity_8]; exact h869
  · rw [gradient_identity_9]; exact h1013
  · rw [gradient_identity_10]; exact h1103
  · rw [gradient_identity_11]; exact h1139
  · rw [gradient_identity_12]; exact h178
  · rw [gradient_identity_13]; exact h1142
  · rw [gradient_identity_14]; exact h1311
  · rw [gradient_identity_15]; exact h16
  · rw [gradient_identity_16]; exact h1313
  · rw [gradient_identity_17]; exact h16

def hessianBalls : Fin 18 → Fin 18 → Ball := ![![b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16],
  ![b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16],
  ![b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16],
  ![b16, b16, b16, b1716, b1915, b1990, b2336, b2535, b2610, b2928, b3135, b3218, b416, b3225, b3548, b16, b3554, b16],
  ![b16, b16, b16, b3725, b3917, b3982, b4149, b4339, b4404, b4571, b4733, b4800, b517, b4805, b4972, b16, b4976, b16],
  ![b16, b16, b16, b5045, b5110, b5200, b5265, b5330, b5418, b5483, b5548, b5608, b564, b5609, b5674, b16, b5675, b16],
  ![b16, b16, b16, b5965, b6132, b6197, b6490, b6657, b6722, b6986, b7155, b7222, b719, b7229, b7498, b16, b7504, b16],
  ![b16, b16, b16, b7671, b7859, b7924, b8091, b8282, b8347, b8514, b8676, b8743, b820, b8748, b8915, b16, b8919, b16],
  ![b16, b16, b16, b8984, b9049, b9135, b9200, b9265, b9354, b9419, b9484, b9544, b867, b9545, b9610, b16, b9611, b16],
  ![b16, b16, b16, b9881, b10048, b10113, b10377, b10544, b10609, b10887, b11056, b11123, b1011, b11130, b11407, b16, b11413, b16],
  ![b16, b16, b16, b11582, b11744, b11809, b11978, b12140, b12205, b12374, b12543, b12610, b1101, b12615, b12784, b16, b12788, b16],
  ![b16, b16, b16, b12855, b12922, b12982, b13049, b13116, b13176, b13243, b13310, b13377, b1137, b13378, b13445, b16, b13446, b16],
  ![b16, b16, b16, b416, b517, b564, b719, b820, b867, b1011, b1101, b1137, b16, b16, b1309, b16, b16, b16],
  ![b16, b16, b16, b13452, b13457, b13458, b13464, b13469, b13470, b13476, b13481, b13482, b16, b16, b13489, b16, b16, b16],
  ![b16, b16, b16, b13767, b13934, b13999, b14268, b14435, b14500, b14771, b14940, b15007, b1309, b15013, b15343, b16, b15349, b16],
  ![b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16],
  ![b16, b16, b16, b15354, b15358, b15359, b15364, b15368, b15369, b15374, b15378, b15379, b16, b16, b15384, b16, b16, b16],
  ![b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16]]

theorem hessian_row_0 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff ⟨0, by decide⟩).diff k) (hessianBalls ⟨0, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_0, hessian_identity_0_0]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_1]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_2]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_3]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_4]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_5]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_6]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_7]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_8]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_9]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_10]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_11]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_12]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_13]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_14]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_15]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_16]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_17]; exact h16

theorem hessian_row_1 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff ⟨1, by decide⟩).diff k) (hessianBalls ⟨1, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_1, hessian_identity_1_0]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_1]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_2]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_3]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_4]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_5]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_6]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_7]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_8]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_9]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_10]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_11]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_12]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_13]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_14]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_15]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_16]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_17]; exact h16

theorem hessian_row_2 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff ⟨2, by decide⟩).diff k) (hessianBalls ⟨2, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_2, hessian_identity_2_0]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_1]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_2]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_3]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_4]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_5]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_6]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_7]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_8]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_9]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_10]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_11]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_12]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_13]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_14]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_15]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_16]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_17]; exact h16

theorem hessian_row_3 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff ⟨3, by decide⟩).diff k) (hessianBalls ⟨3, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_3, hessian_identity_3_0]; exact h16
  · rw [gradient_identity_3, hessian_identity_3_1]; exact h16
  · rw [gradient_identity_3, hessian_identity_3_2]; exact h16
  · rw [gradient_identity_3, hessian_identity_3_3]; exact h1716
  · rw [gradient_identity_3, hessian_identity_3_4]; exact h1915
  · rw [gradient_identity_3, hessian_identity_3_5]; exact h1990
  · rw [gradient_identity_3, hessian_identity_3_6]; exact h2336
  · rw [gradient_identity_3, hessian_identity_3_7]; exact h2535
  · rw [gradient_identity_3, hessian_identity_3_8]; exact h2610
  · rw [gradient_identity_3, hessian_identity_3_9]; exact h2928
  · rw [gradient_identity_3, hessian_identity_3_10]; exact h3135
  · rw [gradient_identity_3, hessian_identity_3_11]; exact h3218
  · rw [gradient_identity_3, hessian_identity_3_12]; exact h416
  · rw [gradient_identity_3, hessian_identity_3_13]; exact h3225
  · rw [gradient_identity_3, hessian_identity_3_14]; exact h3548
  · rw [gradient_identity_3, hessian_identity_3_15]; exact h16
  · rw [gradient_identity_3, hessian_identity_3_16]; exact h3554
  · rw [gradient_identity_3, hessian_identity_3_17]; exact h16

theorem hessian_row_4 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff ⟨4, by decide⟩).diff k) (hessianBalls ⟨4, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_4, hessian_identity_4_0]; exact h16
  · rw [gradient_identity_4, hessian_identity_4_1]; exact h16
  · rw [gradient_identity_4, hessian_identity_4_2]; exact h16
  · rw [gradient_identity_4, hessian_identity_4_3]; exact h3725
  · rw [gradient_identity_4, hessian_identity_4_4]; exact h3917
  · rw [gradient_identity_4, hessian_identity_4_5]; exact h3982
  · rw [gradient_identity_4, hessian_identity_4_6]; exact h4149
  · rw [gradient_identity_4, hessian_identity_4_7]; exact h4339
  · rw [gradient_identity_4, hessian_identity_4_8]; exact h4404
  · rw [gradient_identity_4, hessian_identity_4_9]; exact h4571
  · rw [gradient_identity_4, hessian_identity_4_10]; exact h4733
  · rw [gradient_identity_4, hessian_identity_4_11]; exact h4800
  · rw [gradient_identity_4, hessian_identity_4_12]; exact h517
  · rw [gradient_identity_4, hessian_identity_4_13]; exact h4805
  · rw [gradient_identity_4, hessian_identity_4_14]; exact h4972
  · rw [gradient_identity_4, hessian_identity_4_15]; exact h16
  · rw [gradient_identity_4, hessian_identity_4_16]; exact h4976
  · rw [gradient_identity_4, hessian_identity_4_17]; exact h16

theorem hessian_row_5 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff ⟨5, by decide⟩).diff k) (hessianBalls ⟨5, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_5, hessian_identity_5_0]; exact h16
  · rw [gradient_identity_5, hessian_identity_5_1]; exact h16
  · rw [gradient_identity_5, hessian_identity_5_2]; exact h16
  · rw [gradient_identity_5, hessian_identity_5_3]; exact h5045
  · rw [gradient_identity_5, hessian_identity_5_4]; exact h5110
  · rw [gradient_identity_5, hessian_identity_5_5]; exact h5200
  · rw [gradient_identity_5, hessian_identity_5_6]; exact h5265
  · rw [gradient_identity_5, hessian_identity_5_7]; exact h5330
  · rw [gradient_identity_5, hessian_identity_5_8]; exact h5418
  · rw [gradient_identity_5, hessian_identity_5_9]; exact h5483
  · rw [gradient_identity_5, hessian_identity_5_10]; exact h5548
  · rw [gradient_identity_5, hessian_identity_5_11]; exact h5608
  · rw [gradient_identity_5, hessian_identity_5_12]; exact h564
  · rw [gradient_identity_5, hessian_identity_5_13]; exact h5609
  · rw [gradient_identity_5, hessian_identity_5_14]; exact h5674
  · rw [gradient_identity_5, hessian_identity_5_15]; exact h16
  · rw [gradient_identity_5, hessian_identity_5_16]; exact h5675
  · rw [gradient_identity_5, hessian_identity_5_17]; exact h16

theorem hessian_row_6 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff ⟨6, by decide⟩).diff k) (hessianBalls ⟨6, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_6, hessian_identity_6_0]; exact h16
  · rw [gradient_identity_6, hessian_identity_6_1]; exact h16
  · rw [gradient_identity_6, hessian_identity_6_2]; exact h16
  · rw [gradient_identity_6, hessian_identity_6_3]; exact h5965
  · rw [gradient_identity_6, hessian_identity_6_4]; exact h6132
  · rw [gradient_identity_6, hessian_identity_6_5]; exact h6197
  · rw [gradient_identity_6, hessian_identity_6_6]; exact h6490
  · rw [gradient_identity_6, hessian_identity_6_7]; exact h6657
  · rw [gradient_identity_6, hessian_identity_6_8]; exact h6722
  · rw [gradient_identity_6, hessian_identity_6_9]; exact h6986
  · rw [gradient_identity_6, hessian_identity_6_10]; exact h7155
  · rw [gradient_identity_6, hessian_identity_6_11]; exact h7222
  · rw [gradient_identity_6, hessian_identity_6_12]; exact h719
  · rw [gradient_identity_6, hessian_identity_6_13]; exact h7229
  · rw [gradient_identity_6, hessian_identity_6_14]; exact h7498
  · rw [gradient_identity_6, hessian_identity_6_15]; exact h16
  · rw [gradient_identity_6, hessian_identity_6_16]; exact h7504
  · rw [gradient_identity_6, hessian_identity_6_17]; exact h16

theorem hessian_row_7 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff ⟨7, by decide⟩).diff k) (hessianBalls ⟨7, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_7, hessian_identity_7_0]; exact h16
  · rw [gradient_identity_7, hessian_identity_7_1]; exact h16
  · rw [gradient_identity_7, hessian_identity_7_2]; exact h16
  · rw [gradient_identity_7, hessian_identity_7_3]; exact h7671
  · rw [gradient_identity_7, hessian_identity_7_4]; exact h7859
  · rw [gradient_identity_7, hessian_identity_7_5]; exact h7924
  · rw [gradient_identity_7, hessian_identity_7_6]; exact h8091
  · rw [gradient_identity_7, hessian_identity_7_7]; exact h8282
  · rw [gradient_identity_7, hessian_identity_7_8]; exact h8347
  · rw [gradient_identity_7, hessian_identity_7_9]; exact h8514
  · rw [gradient_identity_7, hessian_identity_7_10]; exact h8676
  · rw [gradient_identity_7, hessian_identity_7_11]; exact h8743
  · rw [gradient_identity_7, hessian_identity_7_12]; exact h820
  · rw [gradient_identity_7, hessian_identity_7_13]; exact h8748
  · rw [gradient_identity_7, hessian_identity_7_14]; exact h8915
  · rw [gradient_identity_7, hessian_identity_7_15]; exact h16
  · rw [gradient_identity_7, hessian_identity_7_16]; exact h8919
  · rw [gradient_identity_7, hessian_identity_7_17]; exact h16

theorem hessian_row_8 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff ⟨8, by decide⟩).diff k) (hessianBalls ⟨8, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_8, hessian_identity_8_0]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_1]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_2]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_3]; exact h8984
  · rw [gradient_identity_8, hessian_identity_8_4]; exact h9049
  · rw [gradient_identity_8, hessian_identity_8_5]; exact h9135
  · rw [gradient_identity_8, hessian_identity_8_6]; exact h9200
  · rw [gradient_identity_8, hessian_identity_8_7]; exact h9265
  · rw [gradient_identity_8, hessian_identity_8_8]; exact h9354
  · rw [gradient_identity_8, hessian_identity_8_9]; exact h9419
  · rw [gradient_identity_8, hessian_identity_8_10]; exact h9484
  · rw [gradient_identity_8, hessian_identity_8_11]; exact h9544
  · rw [gradient_identity_8, hessian_identity_8_12]; exact h867
  · rw [gradient_identity_8, hessian_identity_8_13]; exact h9545
  · rw [gradient_identity_8, hessian_identity_8_14]; exact h9610
  · rw [gradient_identity_8, hessian_identity_8_15]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_16]; exact h9611
  · rw [gradient_identity_8, hessian_identity_8_17]; exact h16

theorem hessian_row_9 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff ⟨9, by decide⟩).diff k) (hessianBalls ⟨9, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_9, hessian_identity_9_0]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_1]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_2]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_3]; exact h9881
  · rw [gradient_identity_9, hessian_identity_9_4]; exact h10048
  · rw [gradient_identity_9, hessian_identity_9_5]; exact h10113
  · rw [gradient_identity_9, hessian_identity_9_6]; exact h10377
  · rw [gradient_identity_9, hessian_identity_9_7]; exact h10544
  · rw [gradient_identity_9, hessian_identity_9_8]; exact h10609
  · rw [gradient_identity_9, hessian_identity_9_9]; exact h10887
  · rw [gradient_identity_9, hessian_identity_9_10]; exact h11056
  · rw [gradient_identity_9, hessian_identity_9_11]; exact h11123
  · rw [gradient_identity_9, hessian_identity_9_12]; exact h1011
  · rw [gradient_identity_9, hessian_identity_9_13]; exact h11130
  · rw [gradient_identity_9, hessian_identity_9_14]; exact h11407
  · rw [gradient_identity_9, hessian_identity_9_15]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_16]; exact h11413
  · rw [gradient_identity_9, hessian_identity_9_17]; exact h16

theorem hessian_row_10 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff ⟨10, by decide⟩).diff k) (hessianBalls ⟨10, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_10, hessian_identity_10_0]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_1]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_2]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_3]; exact h11582
  · rw [gradient_identity_10, hessian_identity_10_4]; exact h11744
  · rw [gradient_identity_10, hessian_identity_10_5]; exact h11809
  · rw [gradient_identity_10, hessian_identity_10_6]; exact h11978
  · rw [gradient_identity_10, hessian_identity_10_7]; exact h12140
  · rw [gradient_identity_10, hessian_identity_10_8]; exact h12205
  · rw [gradient_identity_10, hessian_identity_10_9]; exact h12374
  · rw [gradient_identity_10, hessian_identity_10_10]; exact h12543
  · rw [gradient_identity_10, hessian_identity_10_11]; exact h12610
  · rw [gradient_identity_10, hessian_identity_10_12]; exact h1101
  · rw [gradient_identity_10, hessian_identity_10_13]; exact h12615
  · rw [gradient_identity_10, hessian_identity_10_14]; exact h12784
  · rw [gradient_identity_10, hessian_identity_10_15]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_16]; exact h12788
  · rw [gradient_identity_10, hessian_identity_10_17]; exact h16

theorem hessian_row_11 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff ⟨11, by decide⟩).diff k) (hessianBalls ⟨11, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_11, hessian_identity_11_0]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_1]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_2]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_3]; exact h12855
  · rw [gradient_identity_11, hessian_identity_11_4]; exact h12922
  · rw [gradient_identity_11, hessian_identity_11_5]; exact h12982
  · rw [gradient_identity_11, hessian_identity_11_6]; exact h13049
  · rw [gradient_identity_11, hessian_identity_11_7]; exact h13116
  · rw [gradient_identity_11, hessian_identity_11_8]; exact h13176
  · rw [gradient_identity_11, hessian_identity_11_9]; exact h13243
  · rw [gradient_identity_11, hessian_identity_11_10]; exact h13310
  · rw [gradient_identity_11, hessian_identity_11_11]; exact h13377
  · rw [gradient_identity_11, hessian_identity_11_12]; exact h1137
  · rw [gradient_identity_11, hessian_identity_11_13]; exact h13378
  · rw [gradient_identity_11, hessian_identity_11_14]; exact h13445
  · rw [gradient_identity_11, hessian_identity_11_15]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_16]; exact h13446
  · rw [gradient_identity_11, hessian_identity_11_17]; exact h16

theorem hessian_row_12 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff ⟨12, by decide⟩).diff k) (hessianBalls ⟨12, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_12, hessian_identity_12_0]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_1]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_2]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_3]; exact h416
  · rw [gradient_identity_12, hessian_identity_12_4]; exact h517
  · rw [gradient_identity_12, hessian_identity_12_5]; exact h564
  · rw [gradient_identity_12, hessian_identity_12_6]; exact h719
  · rw [gradient_identity_12, hessian_identity_12_7]; exact h820
  · rw [gradient_identity_12, hessian_identity_12_8]; exact h867
  · rw [gradient_identity_12, hessian_identity_12_9]; exact h1011
  · rw [gradient_identity_12, hessian_identity_12_10]; exact h1101
  · rw [gradient_identity_12, hessian_identity_12_11]; exact h1137
  · rw [gradient_identity_12, hessian_identity_12_12]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_13]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_14]; exact h1309
  · rw [gradient_identity_12, hessian_identity_12_15]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_16]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_17]; exact h16

theorem hessian_row_13 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff ⟨13, by decide⟩).diff k) (hessianBalls ⟨13, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_13, hessian_identity_13_0]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_1]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_2]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_3]; exact h13452
  · rw [gradient_identity_13, hessian_identity_13_4]; exact h13457
  · rw [gradient_identity_13, hessian_identity_13_5]; exact h13458
  · rw [gradient_identity_13, hessian_identity_13_6]; exact h13464
  · rw [gradient_identity_13, hessian_identity_13_7]; exact h13469
  · rw [gradient_identity_13, hessian_identity_13_8]; exact h13470
  · rw [gradient_identity_13, hessian_identity_13_9]; exact h13476
  · rw [gradient_identity_13, hessian_identity_13_10]; exact h13481
  · rw [gradient_identity_13, hessian_identity_13_11]; exact h13482
  · rw [gradient_identity_13, hessian_identity_13_12]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_13]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_14]; exact h13489
  · rw [gradient_identity_13, hessian_identity_13_15]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_16]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_17]; exact h16

theorem hessian_row_14 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff ⟨14, by decide⟩).diff k) (hessianBalls ⟨14, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_14, hessian_identity_14_0]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_1]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_2]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_3]; exact h13767
  · rw [gradient_identity_14, hessian_identity_14_4]; exact h13934
  · rw [gradient_identity_14, hessian_identity_14_5]; exact h13999
  · rw [gradient_identity_14, hessian_identity_14_6]; exact h14268
  · rw [gradient_identity_14, hessian_identity_14_7]; exact h14435
  · rw [gradient_identity_14, hessian_identity_14_8]; exact h14500
  · rw [gradient_identity_14, hessian_identity_14_9]; exact h14771
  · rw [gradient_identity_14, hessian_identity_14_10]; exact h14940
  · rw [gradient_identity_14, hessian_identity_14_11]; exact h15007
  · rw [gradient_identity_14, hessian_identity_14_12]; exact h1309
  · rw [gradient_identity_14, hessian_identity_14_13]; exact h15013
  · rw [gradient_identity_14, hessian_identity_14_14]; exact h15343
  · rw [gradient_identity_14, hessian_identity_14_15]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_16]; exact h15349
  · rw [gradient_identity_14, hessian_identity_14_17]; exact h16

theorem hessian_row_15 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff ⟨15, by decide⟩).diff k) (hessianBalls ⟨15, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_15, hessian_identity_15_0]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_1]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_2]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_3]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_4]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_5]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_6]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_7]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_8]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_9]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_10]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_11]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_12]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_13]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_14]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_15]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_16]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_17]; exact h16

theorem hessian_row_16 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff ⟨16, by decide⟩).diff k) (hessianBalls ⟨16, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_16, hessian_identity_16_0]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_1]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_2]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_3]; exact h15354
  · rw [gradient_identity_16, hessian_identity_16_4]; exact h15358
  · rw [gradient_identity_16, hessian_identity_16_5]; exact h15359
  · rw [gradient_identity_16, hessian_identity_16_6]; exact h15364
  · rw [gradient_identity_16, hessian_identity_16_7]; exact h15368
  · rw [gradient_identity_16, hessian_identity_16_8]; exact h15369
  · rw [gradient_identity_16, hessian_identity_16_9]; exact h15374
  · rw [gradient_identity_16, hessian_identity_16_10]; exact h15378
  · rw [gradient_identity_16, hessian_identity_16_11]; exact h15379
  · rw [gradient_identity_16, hessian_identity_16_12]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_13]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_14]; exact h15384
  · rw [gradient_identity_16, hessian_identity_16_15]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_16]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_17]; exact h16

theorem hessian_row_17 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff ⟨17, by decide⟩).diff k) (hessianBalls ⟨17, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_17, hessian_identity_17_0]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_1]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_2]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_3]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_4]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_5]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_6]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_7]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_8]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_9]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_10]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_11]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_12]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_13]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_14]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_15]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_16]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_17]; exact h16

theorem hessian_enclosures : ∀ j k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩).diff j).diff k) (hessianBalls j k) := by
  intro j
  fin_cases j
  · exact hessian_row_0
  · exact hessian_row_1
  · exact hessian_row_2
  · exact hessian_row_3
  · exact hessian_row_4
  · exact hessian_row_5
  · exact hessian_row_6
  · exact hessian_row_7
  · exact hessian_row_8
  · exact hessian_row_9
  · exact hessian_row_10
  · exact hessian_row_11
  · exact hessian_row_12
  · exact hessian_row_13
  · exact hessian_row_14
  · exact hessian_row_15
  · exact hessian_row_16
  · exact hessian_row_17

#print axioms optical_enclosure

end Risley.P3NineS000A0Box
