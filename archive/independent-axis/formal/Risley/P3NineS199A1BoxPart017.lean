import Risley.P3NineS199A1BoxPart016

namespace Risley.P3NineS199A1Box

open Risley.OpticalExpr Risley.RationalEnclosure Risley.OpticalEnclosure

set_option maxRecDepth 100000

set_option maxHeartbeats 0

set_option linter.style.longLine false

set_option linter.style.setOption false

theorem derivative_1538_9 : e1538.diff ⟨9, by decide⟩ = e24044 := (congrArg₂ Expr.smartAdd derivative_1536_9 derivative_1537_9).trans (by with_unfolding_all rfl)

theorem derivative_1539_9 : e1539.diff ⟨9, by decide⟩ = e24047 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1538_9) (congrArg (Expr.smartMul e1538) derivative_115_9)).trans (by with_unfolding_all rfl)

theorem derivative_1540_9 : e1540.diff ⟨9, by decide⟩ = e24048 := (congrArg₂ Expr.smartAdd derivative_1528_9 derivative_1539_9).trans (by with_unfolding_all rfl)

theorem derivative_1541_9 : e1541.diff ⟨9, by decide⟩ = e24051 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e296) derivative_1540_9) (congrArg (Expr.smartMul e1540) derivative_296_9)).trans (by with_unfolding_all rfl)

theorem derivative_1542_9 : e1542.diff ⟨9, by decide⟩ = e24054 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1541_9) (congrArg (Expr.smartMul e1541) derivative_122_9)).trans (by with_unfolding_all rfl)

theorem derivative_1543_9 : e1543.diff ⟨9, by decide⟩ = e24057 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1535_9) (congrArg (Expr.smartMul e1535) derivative_97_9)).trans (by with_unfolding_all rfl)

theorem derivative_1544_9 : e1544.diff ⟨9, by decide⟩ = e24060 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1516_9) (congrArg (Expr.smartMul e1516) derivative_108_9)).trans (by with_unfolding_all rfl)

theorem derivative_1545_9 : e1545.diff ⟨9, by decide⟩ = e24061 := (congrArg₂ Expr.smartAdd derivative_1543_9 derivative_1544_9).trans (by with_unfolding_all rfl)

theorem derivative_1546_9 : e1546.diff ⟨9, by decide⟩ = e24064 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1545_9) (congrArg (Expr.smartMul e1545) derivative_124_9)).trans (by with_unfolding_all rfl)

theorem derivative_1547_9 : e1547.diff ⟨9, by decide⟩ = e24065 := (congrArg₂ Expr.smartAdd derivative_1542_9 derivative_1546_9).trans (by with_unfolding_all rfl)

theorem derivative_1548_9 : e1548.diff ⟨9, by decide⟩ = e24068 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1547_9) (congrArg (Expr.smartMul e1547) derivative_129_9)).trans (by with_unfolding_all rfl)

theorem derivative_1549_9 : e1549.diff ⟨9, by decide⟩ = e24069 := (congrArg₂ Expr.smartAdd derivative_1523_9 derivative_1548_9).trans (by with_unfolding_all rfl)

theorem derivative_1550_9 : e1550.diff ⟨9, by decide⟩ = e24072 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e331) derivative_1538_9) (congrArg (Expr.smartMul e1538) derivative_331_9)).trans (by with_unfolding_all rfl)

theorem derivative_1551_9 : e1551.diff ⟨9, by decide⟩ = e24075 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1550_9) (congrArg (Expr.smartMul e1550) derivative_119_9)).trans (by with_unfolding_all rfl)

theorem derivative_1552_9 : e1552.diff ⟨9, by decide⟩ = e24076 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1531_9) (congrArg (Expr.smartMul e1531) derivative_101_9)).trans (by with_unfolding_all rfl)

theorem derivative_1553_9 : e1553.diff ⟨9, by decide⟩ = e24077 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1535_9) (congrArg (Expr.smartMul e1535) derivative_86_9)).trans (by with_unfolding_all rfl)

theorem derivative_1554_9 : e1554.diff ⟨9, by decide⟩ = e24078 := (congrArg Expr.smartNeg derivative_1553_9).trans (by with_unfolding_all rfl)

theorem derivative_1555_9 : e1555.diff ⟨9, by decide⟩ = e24079 := (congrArg₂ Expr.smartAdd derivative_1552_9 derivative_1554_9).trans (by with_unfolding_all rfl)

theorem derivative_1556_9 : e1556.diff ⟨9, by decide⟩ = e24082 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1555_9) (congrArg (Expr.smartMul e1555) derivative_120_9)).trans (by with_unfolding_all rfl)

theorem derivative_1557_9 : e1557.diff ⟨9, by decide⟩ = e24083 := (congrArg₂ Expr.smartAdd derivative_1551_9 derivative_1556_9).trans (by with_unfolding_all rfl)

theorem derivative_1558_9 : e1558.diff ⟨9, by decide⟩ = e24084 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1557_9) (congrArg (Expr.smartMul e1557) derivative_73_9)).trans (by with_unfolding_all rfl)

theorem derivative_1559_9 : e1559.diff ⟨9, by decide⟩ = e24085 := (congrArg₂ Expr.smartAdd derivative_1549_9 derivative_1558_9).trans (by with_unfolding_all rfl)

theorem derivative_1560_9 : e1560.diff ⟨9, by decide⟩ = e24088 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1557_9) (congrArg (Expr.smartMul e1557) derivative_121_9)).trans (by with_unfolding_all rfl)

theorem derivative_1561_9 : e1561.diff ⟨9, by decide⟩ = e24089 := (congrArg₂ Expr.smartAdd derivative_1560_9 derivative_1560_9).trans (by with_unfolding_all rfl)

theorem derivative_1562_9 : e1562.diff ⟨9, by decide⟩ = e24092 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e351) derivative_1561_9) (congrArg (Expr.smartMul e1561) derivative_351_9)).trans (by with_unfolding_all rfl)

theorem derivative_1563_9 : e1563.diff ⟨9, by decide⟩ = e24095 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e349) derivative_1562_9) (congrArg (Expr.smartMul e1562) derivative_349_9)).trans (by with_unfolding_all rfl)

theorem derivative_1564_9 : e1564.diff ⟨9, by decide⟩ = e24098 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1563_9) (congrArg (Expr.smartMul e1563) derivative_121_9)).trans (by with_unfolding_all rfl)

theorem derivative_1565_9 : e1565.diff ⟨9, by decide⟩ = e24101 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1557_9) (congrArg (Expr.smartMul e1557) derivative_147_9)).trans (by with_unfolding_all rfl)

theorem derivative_1566_9 : e1566.diff ⟨9, by decide⟩ = e24102 := (congrArg₂ Expr.smartAdd derivative_1564_9 derivative_1565_9).trans (by with_unfolding_all rfl)

theorem derivative_1567_9 : e1567.diff ⟨9, by decide⟩ = e24105 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1566_9) (congrArg (Expr.smartMul e1566) derivative_148_9)).trans (by with_unfolding_all rfl)

theorem derivative_1568_9 : e1568.diff ⟨9, by decide⟩ = e24106 := (congrArg₂ Expr.smartAdd derivative_1567_9 derivative_1567_9).trans (by with_unfolding_all rfl)

theorem derivative_1569_9 : e1569.diff ⟨9, by decide⟩ = e24107 := (congrArg Expr.smartNeg derivative_1568_9).trans (by with_unfolding_all rfl)

theorem derivative_1570_9 : e1570.diff ⟨9, by decide⟩ = e24110 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e346) derivative_1569_9) (congrArg (Expr.smartMul e1569) derivative_346_9)).trans (by with_unfolding_all rfl)

theorem derivative_1571_9 : e1571.diff ⟨9, by decide⟩ = e24113 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e344) derivative_1570_9) (congrArg (Expr.smartMul e1570) derivative_344_9)).trans (by with_unfolding_all rfl)

theorem derivative_1572_9 : e1572.diff ⟨9, by decide⟩ = e24116 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1571_9) (congrArg (Expr.smartMul e1571) derivative_183_9)).trans (by with_unfolding_all rfl)

theorem derivative_1573_9 : e1573.diff ⟨9, by decide⟩ = e24117 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1566_9) (congrArg (Expr.smartMul e1566) derivative_67_9)).trans (by with_unfolding_all rfl)

theorem derivative_1574_9 : e1574.diff ⟨9, by decide⟩ = e24120 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1573_9) (congrArg (Expr.smartMul e1573) derivative_184_9)).trans (by with_unfolding_all rfl)

theorem derivative_1575_9 : e1575.diff ⟨9, by decide⟩ = e24121 := (congrArg₂ Expr.smartAdd derivative_1572_9 derivative_1574_9).trans (by with_unfolding_all rfl)

theorem derivative_1576_9 : e1576.diff ⟨9, by decide⟩ = e24122 := (congrArg₂ Expr.smartAdd derivative_1559_9 derivative_1575_9).trans (by with_unfolding_all rfl)

theorem derivative_1577_9 : e1577.diff ⟨9, by decide⟩ = e24125 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1576_9) (congrArg (Expr.smartMul e1576) derivative_182_9)).trans (by with_unfolding_all rfl)

theorem derivative_1578_9 : e1578.diff ⟨9, by decide⟩ = e24126 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1570_9) (congrArg (Expr.smartMul e1570) derivative_158_9)).trans (by with_unfolding_all rfl)

theorem derivative_1579_9 : e1579.diff ⟨9, by decide⟩ = e24127 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1566_9) (congrArg (Expr.smartMul e1566) derivative_143_9)).trans (by with_unfolding_all rfl)

theorem derivative_1580_9 : e1580.diff ⟨9, by decide⟩ = e24128 := (congrArg Expr.smartNeg derivative_1579_9).trans (by with_unfolding_all rfl)

theorem derivative_1581_9 : e1581.diff ⟨9, by decide⟩ = e24129 := (congrArg₂ Expr.smartAdd derivative_1578_9 derivative_1580_9).trans (by with_unfolding_all rfl)

theorem derivative_1582_9 : e1582.diff ⟨9, by decide⟩ = e24132 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1581_9) (congrArg (Expr.smartMul e1581) derivative_168_9)).trans (by with_unfolding_all rfl)

theorem derivative_1583_9 : e1583.diff ⟨9, by decide⟩ = e24133 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1566_9) (congrArg (Expr.smartMul e1566) derivative_158_9)).trans (by with_unfolding_all rfl)

theorem derivative_1584_9 : e1584.diff ⟨9, by decide⟩ = e24134 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1570_9) (congrArg (Expr.smartMul e1570) derivative_143_9)).trans (by with_unfolding_all rfl)

theorem derivative_1585_9 : e1585.diff ⟨9, by decide⟩ = e24135 := (congrArg₂ Expr.smartAdd derivative_1583_9 derivative_1584_9).trans (by with_unfolding_all rfl)

theorem derivative_1586_9 : e1586.diff ⟨9, by decide⟩ = e24138 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1585_9) (congrArg (Expr.smartMul e1585) derivative_161_9)).trans (by with_unfolding_all rfl)

theorem derivative_1587_9 : e1587.diff ⟨9, by decide⟩ = e24139 := (congrArg₂ Expr.smartAdd derivative_1586_9 derivative_1586_9).trans (by with_unfolding_all rfl)

theorem derivative_1588_9 : e1588.diff ⟨9, by decide⟩ = e24140 := (congrArg Expr.smartNeg derivative_1587_9).trans (by with_unfolding_all rfl)

theorem derivative_1589_9 : e1589.diff ⟨9, by decide⟩ = e24143 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e383) derivative_1588_9) (congrArg (Expr.smartMul e1588) derivative_383_9)).trans (by with_unfolding_all rfl)

theorem derivative_1590_9 : e1590.diff ⟨9, by decide⟩ = e24144 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1589_9) (congrArg (Expr.smartMul e1589) derivative_158_9)).trans (by with_unfolding_all rfl)

theorem derivative_1591_9 : e1591.diff ⟨9, by decide⟩ = e24145 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1585_9) (congrArg (Expr.smartMul e1585) derivative_143_9)).trans (by with_unfolding_all rfl)

theorem derivative_1592_9 : e1592.diff ⟨9, by decide⟩ = e24146 := (congrArg₂ Expr.smartAdd derivative_1590_9 derivative_1591_9).trans (by with_unfolding_all rfl)

theorem derivative_1593_9 : e1593.diff ⟨9, by decide⟩ = e24149 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1592_9) (congrArg (Expr.smartMul e1592) derivative_172_9)).trans (by with_unfolding_all rfl)

theorem derivative_1594_9 : e1594.diff ⟨9, by decide⟩ = e24150 := (congrArg₂ Expr.smartAdd derivative_1582_9 derivative_1593_9).trans (by with_unfolding_all rfl)

theorem derivative_1595_9 : e1595.diff ⟨9, by decide⟩ = e24153 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e372) derivative_1594_9) (congrArg (Expr.smartMul e1594) derivative_372_9)).trans (by with_unfolding_all rfl)

theorem derivative_1596_9 : e1596.diff ⟨9, by decide⟩ = e24156 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1595_9) (congrArg (Expr.smartMul e1595) derivative_179_9)).trans (by with_unfolding_all rfl)

theorem derivative_1597_9 : e1597.diff ⟨9, by decide⟩ = e24159 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1589_9) (congrArg (Expr.smartMul e1589) derivative_154_9)).trans (by with_unfolding_all rfl)

theorem derivative_1598_9 : e1598.diff ⟨9, by decide⟩ = e24162 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1570_9) (congrArg (Expr.smartMul e1570) derivative_165_9)).trans (by with_unfolding_all rfl)

theorem derivative_1599_9 : e1599.diff ⟨9, by decide⟩ = e24163 := (congrArg₂ Expr.smartAdd derivative_1597_9 derivative_1598_9).trans (by with_unfolding_all rfl)

theorem derivative_1600_9 : e1600.diff ⟨9, by decide⟩ = e24166 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1599_9) (congrArg (Expr.smartMul e1599) derivative_181_9)).trans (by with_unfolding_all rfl)

theorem derivative_1601_9 : e1601.diff ⟨9, by decide⟩ = e24167 := (congrArg₂ Expr.smartAdd derivative_1596_9 derivative_1600_9).trans (by with_unfolding_all rfl)

theorem derivative_1602_9 : e1602.diff ⟨9, by decide⟩ = e24170 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1601_9) (congrArg (Expr.smartMul e1601) derivative_186_9)).trans (by with_unfolding_all rfl)

theorem derivative_1603_9 : e1603.diff ⟨9, by decide⟩ = e24171 := (congrArg₂ Expr.smartAdd derivative_1577_9 derivative_1602_9).trans (by with_unfolding_all rfl)

theorem derivative_1604_9 : e1604.diff ⟨9, by decide⟩ = e24174 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e407) derivative_1592_9) (congrArg (Expr.smartMul e1592) derivative_407_9)).trans (by with_unfolding_all rfl)

theorem derivative_1605_9 : e1605.diff ⟨9, by decide⟩ = e24177 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1604_9) (congrArg (Expr.smartMul e1604) derivative_176_9)).trans (by with_unfolding_all rfl)

theorem derivative_1606_9 : e1606.diff ⟨9, by decide⟩ = e24178 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1585_9) (congrArg (Expr.smartMul e1585) derivative_158_9)).trans (by with_unfolding_all rfl)

theorem derivative_1607_9 : e1607.diff ⟨9, by decide⟩ = e24179 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1589_9) (congrArg (Expr.smartMul e1589) derivative_143_9)).trans (by with_unfolding_all rfl)

theorem derivative_1608_9 : e1608.diff ⟨9, by decide⟩ = e24180 := (congrArg Expr.smartNeg derivative_1607_9).trans (by with_unfolding_all rfl)

theorem derivative_1609_9 : e1609.diff ⟨9, by decide⟩ = e24181 := (congrArg₂ Expr.smartAdd derivative_1606_9 derivative_1608_9).trans (by with_unfolding_all rfl)

theorem derivative_1610_9 : e1610.diff ⟨9, by decide⟩ = e24184 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1609_9) (congrArg (Expr.smartMul e1609) derivative_177_9)).trans (by with_unfolding_all rfl)

theorem derivative_1611_9 : e1611.diff ⟨9, by decide⟩ = e24185 := (congrArg₂ Expr.smartAdd derivative_1605_9 derivative_1610_9).trans (by with_unfolding_all rfl)

theorem derivative_1612_9 : e1612.diff ⟨9, by decide⟩ = e24186 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1611_9) (congrArg (Expr.smartMul e1611) derivative_188_9)).trans (by with_unfolding_all rfl)

theorem derivative_1613_9 : e1613.diff ⟨9, by decide⟩ = e24187 := (congrArg₂ Expr.smartAdd derivative_1603_9 derivative_1612_9).trans (by with_unfolding_all rfl)

theorem derivative_195_10 : e195.diff ⟨10, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_5_10).trans (by with_unfolding_all rfl)

theorem derivative_1445_10 : e1445.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e195) derivative_2_10) (congrArg (Expr.smartMul e2) derivative_195_10)).trans (by with_unfolding_all rfl)

theorem derivative_192_10 : e192.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_10) (congrArg (Expr.smartMul e6) derivative_6_10)).trans (by with_unfolding_all rfl)

theorem derivative_193_10 : e193.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e192 e192)))) derivative_192_10).trans (by with_unfolding_all rfl)

theorem derivative_194_10 : e194.diff ⟨10, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_193_10).trans (by with_unfolding_all rfl)

theorem derivative_1446_10 : e1446.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_1445_10) (congrArg (Expr.smartMul e1445) derivative_194_10)).trans (by with_unfolding_all rfl)

theorem derivative_1447_10 : e1447.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1446_10) (congrArg (Expr.smartMul e1446) derivative_5_10)).trans (by with_unfolding_all rfl)

theorem derivative_1448_10 : e1448.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_10) (congrArg (Expr.smartMul e2) derivative_6_10)).trans (by with_unfolding_all rfl)

theorem derivative_1449_10 : e1449.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1448_10) (congrArg (Expr.smartMul e1448) derivative_7_10)).trans (by with_unfolding_all rfl)

theorem derivative_1450_10 : e1450.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1447_10 derivative_1449_10).trans (by with_unfolding_all rfl)

theorem derivative_1451_10 : e1451.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1450_10) (congrArg (Expr.smartMul e1450) derivative_10_10)).trans (by with_unfolding_all rfl)

theorem derivative_1452_10 : e1452.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1450_10) (congrArg (Expr.smartMul e1450) derivative_8_10)).trans (by with_unfolding_all rfl)

theorem derivative_1453_10 : e1453.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1452_10 derivative_1452_10).trans (by with_unfolding_all rfl)

theorem derivative_204_10 : e204.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_10) (congrArg (Expr.smartMul e30) derivative_13_10)).trans (by with_unfolding_all rfl)

theorem derivative_205_10 : e205.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e204 e204)))) derivative_204_10).trans (by with_unfolding_all rfl)

theorem derivative_1454_10 : e1454.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e205) derivative_1453_10) (congrArg (Expr.smartMul e1453) derivative_205_10)).trans (by with_unfolding_all rfl)

theorem derivative_201_10 : e201.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_10) (congrArg (Expr.smartMul e30) derivative_30_10)).trans (by with_unfolding_all rfl)

theorem derivative_202_10 : e202.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e201 e201)))) derivative_201_10).trans (by with_unfolding_all rfl)

theorem derivative_203_10 : e203.diff ⟨10, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_202_10).trans (by with_unfolding_all rfl)

theorem derivative_1455_10 : e1455.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e203) derivative_1454_10) (congrArg (Expr.smartMul e1454) derivative_203_10)).trans (by with_unfolding_all rfl)

theorem derivative_1456_10 : e1456.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1455_10) (congrArg (Expr.smartMul e1455) derivative_8_10)).trans (by with_unfolding_all rfl)

theorem derivative_1457_10 : e1457.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1450_10) (congrArg (Expr.smartMul e1450) derivative_31_10)).trans (by with_unfolding_all rfl)

theorem derivative_1458_10 : e1458.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1456_10 derivative_1457_10).trans (by with_unfolding_all rfl)

theorem derivative_1459_10 : e1459.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1458_10) (congrArg (Expr.smartMul e1458) derivative_32_10)).trans (by with_unfolding_all rfl)

theorem derivative_1460_10 : e1460.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1459_10 derivative_1459_10).trans (by with_unfolding_all rfl)

theorem derivative_1461_10 : e1461.diff ⟨10, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1460_10).trans (by with_unfolding_all rfl)

theorem derivative_1462_10 : e1462.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e200) derivative_1461_10) (congrArg (Expr.smartMul e1461) derivative_200_10)).trans (by with_unfolding_all rfl)

theorem derivative_1463_10 : e1463.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e198) derivative_1462_10) (congrArg (Expr.smartMul e1462) derivative_198_10)).trans (by with_unfolding_all rfl)

theorem derivative_1464_10 : e1464.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1463_10) (congrArg (Expr.smartMul e1463) derivative_68_10)).trans (by with_unfolding_all rfl)

theorem derivative_1465_10 : e1465.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1458_10) (congrArg (Expr.smartMul e1458) derivative_67_10)).trans (by with_unfolding_all rfl)

theorem derivative_1466_10 : e1466.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1465_10) (congrArg (Expr.smartMul e1465) derivative_69_10)).trans (by with_unfolding_all rfl)

theorem derivative_1467_10 : e1467.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1464_10 derivative_1466_10).trans (by with_unfolding_all rfl)

theorem derivative_1468_10 : e1468.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1451_10 derivative_1467_10).trans (by with_unfolding_all rfl)

theorem derivative_1469_10 : e1469.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1468_10) (congrArg (Expr.smartMul e1468) derivative_66_10)).trans (by with_unfolding_all rfl)

theorem derivative_1470_10 : e1470.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1462_10) (congrArg (Expr.smartMul e1462) derivative_42_10)).trans (by with_unfolding_all rfl)

theorem derivative_1471_10 : e1471.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1458_10) (congrArg (Expr.smartMul e1458) derivative_26_10)).trans (by with_unfolding_all rfl)

theorem derivative_1472_10 : e1472.diff ⟨10, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1471_10).trans (by with_unfolding_all rfl)

theorem derivative_1473_10 : e1473.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1470_10 derivative_1472_10).trans (by with_unfolding_all rfl)

theorem derivative_1474_10 : e1474.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1473_10) (congrArg (Expr.smartMul e1473) derivative_52_10)).trans (by with_unfolding_all rfl)

theorem derivative_1475_10 : e1475.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1458_10) (congrArg (Expr.smartMul e1458) derivative_42_10)).trans (by with_unfolding_all rfl)

theorem derivative_1476_10 : e1476.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1462_10) (congrArg (Expr.smartMul e1462) derivative_26_10)).trans (by with_unfolding_all rfl)

theorem derivative_1477_10 : e1477.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1475_10 derivative_1476_10).trans (by with_unfolding_all rfl)

theorem derivative_1478_10 : e1478.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1477_10) (congrArg (Expr.smartMul e1477) derivative_45_10)).trans (by with_unfolding_all rfl)

theorem derivative_1479_10 : e1479.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1478_10 derivative_1478_10).trans (by with_unfolding_all rfl)

theorem derivative_1480_10 : e1480.diff ⟨10, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1479_10).trans (by with_unfolding_all rfl)

theorem derivative_1481_10 : e1481.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1480_10) (congrArg (Expr.smartMul e1480) derivative_227_10)).trans (by with_unfolding_all rfl)

theorem derivative_1482_10 : e1482.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1481_10) (congrArg (Expr.smartMul e1481) derivative_42_10)).trans (by with_unfolding_all rfl)

theorem derivative_1483_10 : e1483.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1477_10) (congrArg (Expr.smartMul e1477) derivative_26_10)).trans (by with_unfolding_all rfl)

theorem derivative_1484_10 : e1484.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1482_10 derivative_1483_10).trans (by with_unfolding_all rfl)

theorem derivative_1485_10 : e1485.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1484_10) (congrArg (Expr.smartMul e1484) derivative_56_10)).trans (by with_unfolding_all rfl)

theorem derivative_1486_10 : e1486.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1474_10 derivative_1485_10).trans (by with_unfolding_all rfl)

theorem derivative_1487_10 : e1487.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e208) derivative_1486_10) (congrArg (Expr.smartMul e1486) derivative_208_10)).trans (by with_unfolding_all rfl)

theorem derivative_1488_10 : e1488.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1487_10) (congrArg (Expr.smartMul e1487) derivative_63_10)).trans (by with_unfolding_all rfl)

theorem derivative_1489_10 : e1489.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1481_10) (congrArg (Expr.smartMul e1481) derivative_38_10)).trans (by with_unfolding_all rfl)

theorem derivative_1490_10 : e1490.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1462_10) (congrArg (Expr.smartMul e1462) derivative_49_10)).trans (by with_unfolding_all rfl)

theorem derivative_1491_10 : e1491.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1489_10 derivative_1490_10).trans (by with_unfolding_all rfl)

theorem derivative_1492_10 : e1492.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1491_10) (congrArg (Expr.smartMul e1491) derivative_65_10)).trans (by with_unfolding_all rfl)

theorem derivative_1493_10 : e1493.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1488_10 derivative_1492_10).trans (by with_unfolding_all rfl)

theorem derivative_1494_10 : e1494.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1493_10) (congrArg (Expr.smartMul e1493) derivative_71_10)).trans (by with_unfolding_all rfl)

theorem derivative_1495_10 : e1495.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1469_10 derivative_1494_10).trans (by with_unfolding_all rfl)

theorem derivative_1496_10 : e1496.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1484_10) (congrArg (Expr.smartMul e1484) derivative_251_10)).trans (by with_unfolding_all rfl)

theorem derivative_1497_10 : e1497.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1496_10) (congrArg (Expr.smartMul e1496) derivative_60_10)).trans (by with_unfolding_all rfl)

theorem derivative_1498_10 : e1498.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1477_10) (congrArg (Expr.smartMul e1477) derivative_42_10)).trans (by with_unfolding_all rfl)

theorem derivative_1499_10 : e1499.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1481_10) (congrArg (Expr.smartMul e1481) derivative_26_10)).trans (by with_unfolding_all rfl)

theorem derivative_1500_10 : e1500.diff ⟨10, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1499_10).trans (by with_unfolding_all rfl)

theorem derivative_1501_10 : e1501.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1498_10 derivative_1500_10).trans (by with_unfolding_all rfl)

theorem derivative_1502_10 : e1502.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1501_10) (congrArg (Expr.smartMul e1501) derivative_61_10)).trans (by with_unfolding_all rfl)

theorem derivative_1503_10 : e1503.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1497_10 derivative_1502_10).trans (by with_unfolding_all rfl)

theorem derivative_1504_10 : e1504.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1503_10) (congrArg (Expr.smartMul e1503) derivative_73_10)).trans (by with_unfolding_all rfl)

theorem derivative_1505_10 : e1505.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1495_10 derivative_1504_10).trans (by with_unfolding_all rfl)

theorem derivative_1506_10 : e1506.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1503_10) (congrArg (Expr.smartMul e1503) derivative_62_10)).trans (by with_unfolding_all rfl)

theorem derivative_1507_10 : e1507.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1506_10 derivative_1506_10).trans (by with_unfolding_all rfl)

theorem derivative_1508_10 : e1508.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e275) derivative_1507_10) (congrArg (Expr.smartMul e1507) derivative_275_10)).trans (by with_unfolding_all rfl)

theorem derivative_1509_10 : e1509.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e273) derivative_1508_10) (congrArg (Expr.smartMul e1508) derivative_273_10)).trans (by with_unfolding_all rfl)

theorem derivative_1510_10 : e1510.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1509_10) (congrArg (Expr.smartMul e1509) derivative_62_10)).trans (by with_unfolding_all rfl)

theorem derivative_1511_10 : e1511.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1503_10) (congrArg (Expr.smartMul e1503) derivative_90_10)).trans (by with_unfolding_all rfl)

theorem derivative_1512_10 : e1512.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1510_10 derivative_1511_10).trans (by with_unfolding_all rfl)

theorem derivative_1513_10 : e1513.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1512_10) (congrArg (Expr.smartMul e1512) derivative_91_10)).trans (by with_unfolding_all rfl)

theorem derivative_1514_10 : e1514.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1513_10 derivative_1513_10).trans (by with_unfolding_all rfl)

theorem derivative_1515_10 : e1515.diff ⟨10, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1514_10).trans (by with_unfolding_all rfl)

theorem derivative_1516_10 : e1516.diff ⟨10, by decide⟩ = e24188 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e270) derivative_1515_10) (congrArg (Expr.smartMul e1515) derivative_270_10)).trans (by with_unfolding_all rfl)

theorem derivative_1517_10 : e1517.diff ⟨10, by decide⟩ = e24191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e268) derivative_1516_10) (congrArg (Expr.smartMul e1516) derivative_268_10)).trans (by with_unfolding_all rfl)

theorem derivative_1518_10 : e1518.diff ⟨10, by decide⟩ = e24192 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1517_10) (congrArg (Expr.smartMul e1517) derivative_126_10)).trans (by with_unfolding_all rfl)

theorem derivative_1519_10 : e1519.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1512_10) (congrArg (Expr.smartMul e1512) derivative_67_10)).trans (by with_unfolding_all rfl)

theorem derivative_1520_10 : e1520.diff ⟨10, by decide⟩ = e24193 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1519_10) (congrArg (Expr.smartMul e1519) derivative_127_10)).trans (by with_unfolding_all rfl)

theorem derivative_1521_10 : e1521.diff ⟨10, by decide⟩ = e24194 := (congrArg₂ Expr.smartAdd derivative_1518_10 derivative_1520_10).trans (by with_unfolding_all rfl)

theorem derivative_1522_10 : e1522.diff ⟨10, by decide⟩ = e24194 := (congrArg₂ Expr.smartAdd derivative_1505_10 derivative_1521_10).trans (by with_unfolding_all rfl)

theorem derivative_1523_10 : e1523.diff ⟨10, by decide⟩ = e24197 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1522_10) (congrArg (Expr.smartMul e1522) derivative_125_10)).trans (by with_unfolding_all rfl)

theorem derivative_1524_10 : e1524.diff ⟨10, by decide⟩ = e24198 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1516_10) (congrArg (Expr.smartMul e1516) derivative_101_10)).trans (by with_unfolding_all rfl)

theorem derivative_1525_10 : e1525.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1512_10) (congrArg (Expr.smartMul e1512) derivative_86_10)).trans (by with_unfolding_all rfl)

theorem derivative_1526_10 : e1526.diff ⟨10, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1525_10).trans (by with_unfolding_all rfl)

theorem derivative_1527_10 : e1527.diff ⟨10, by decide⟩ = e24198 := (congrArg₂ Expr.smartAdd derivative_1524_10 derivative_1526_10).trans (by with_unfolding_all rfl)

theorem derivative_1528_10 : e1528.diff ⟨10, by decide⟩ = e24201 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1527_10) (congrArg (Expr.smartMul e1527) derivative_111_10)).trans (by with_unfolding_all rfl)

theorem derivative_1529_10 : e1529.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1512_10) (congrArg (Expr.smartMul e1512) derivative_101_10)).trans (by with_unfolding_all rfl)

theorem derivative_1530_10 : e1530.diff ⟨10, by decide⟩ = e24202 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1516_10) (congrArg (Expr.smartMul e1516) derivative_86_10)).trans (by with_unfolding_all rfl)

theorem derivative_1531_10 : e1531.diff ⟨10, by decide⟩ = e24202 := (congrArg₂ Expr.smartAdd derivative_1529_10 derivative_1530_10).trans (by with_unfolding_all rfl)

theorem derivative_1532_10 : e1532.diff ⟨10, by decide⟩ = e24205 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1531_10) (congrArg (Expr.smartMul e1531) derivative_104_10)).trans (by with_unfolding_all rfl)

theorem derivative_1533_10 : e1533.diff ⟨10, by decide⟩ = e24206 := (congrArg₂ Expr.smartAdd derivative_1532_10 derivative_1532_10).trans (by with_unfolding_all rfl)

theorem derivative_1534_10 : e1534.diff ⟨10, by decide⟩ = e24207 := (congrArg Expr.smartNeg derivative_1533_10).trans (by with_unfolding_all rfl)

theorem derivative_1535_10 : e1535.diff ⟨10, by decide⟩ = e24210 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e307) derivative_1534_10) (congrArg (Expr.smartMul e1534) derivative_307_10)).trans (by with_unfolding_all rfl)

theorem derivative_1536_10 : e1536.diff ⟨10, by decide⟩ = e24211 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1535_10) (congrArg (Expr.smartMul e1535) derivative_101_10)).trans (by with_unfolding_all rfl)

theorem derivative_1537_10 : e1537.diff ⟨10, by decide⟩ = e24212 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1531_10) (congrArg (Expr.smartMul e1531) derivative_86_10)).trans (by with_unfolding_all rfl)

theorem derivative_1538_10 : e1538.diff ⟨10, by decide⟩ = e24213 := (congrArg₂ Expr.smartAdd derivative_1536_10 derivative_1537_10).trans (by with_unfolding_all rfl)

theorem derivative_1539_10 : e1539.diff ⟨10, by decide⟩ = e24216 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1538_10) (congrArg (Expr.smartMul e1538) derivative_115_10)).trans (by with_unfolding_all rfl)

theorem derivative_1540_10 : e1540.diff ⟨10, by decide⟩ = e24217 := (congrArg₂ Expr.smartAdd derivative_1528_10 derivative_1539_10).trans (by with_unfolding_all rfl)

theorem derivative_1541_10 : e1541.diff ⟨10, by decide⟩ = e24220 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e296) derivative_1540_10) (congrArg (Expr.smartMul e1540) derivative_296_10)).trans (by with_unfolding_all rfl)

theorem derivative_1542_10 : e1542.diff ⟨10, by decide⟩ = e24223 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1541_10) (congrArg (Expr.smartMul e1541) derivative_122_10)).trans (by with_unfolding_all rfl)

theorem derivative_1543_10 : e1543.diff ⟨10, by decide⟩ = e24226 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1535_10) (congrArg (Expr.smartMul e1535) derivative_97_10)).trans (by with_unfolding_all rfl)

theorem derivative_1544_10 : e1544.diff ⟨10, by decide⟩ = e24229 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1516_10) (congrArg (Expr.smartMul e1516) derivative_108_10)).trans (by with_unfolding_all rfl)

theorem derivative_1545_10 : e1545.diff ⟨10, by decide⟩ = e24230 := (congrArg₂ Expr.smartAdd derivative_1543_10 derivative_1544_10).trans (by with_unfolding_all rfl)

theorem derivative_1546_10 : e1546.diff ⟨10, by decide⟩ = e24233 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1545_10) (congrArg (Expr.smartMul e1545) derivative_124_10)).trans (by with_unfolding_all rfl)

theorem derivative_1547_10 : e1547.diff ⟨10, by decide⟩ = e24234 := (congrArg₂ Expr.smartAdd derivative_1542_10 derivative_1546_10).trans (by with_unfolding_all rfl)

theorem derivative_1548_10 : e1548.diff ⟨10, by decide⟩ = e24237 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1547_10) (congrArg (Expr.smartMul e1547) derivative_129_10)).trans (by with_unfolding_all rfl)

theorem derivative_1549_10 : e1549.diff ⟨10, by decide⟩ = e24238 := (congrArg₂ Expr.smartAdd derivative_1523_10 derivative_1548_10).trans (by with_unfolding_all rfl)

theorem derivative_1550_10 : e1550.diff ⟨10, by decide⟩ = e24241 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e331) derivative_1538_10) (congrArg (Expr.smartMul e1538) derivative_331_10)).trans (by with_unfolding_all rfl)

theorem derivative_1551_10 : e1551.diff ⟨10, by decide⟩ = e24244 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1550_10) (congrArg (Expr.smartMul e1550) derivative_119_10)).trans (by with_unfolding_all rfl)

theorem derivative_1552_10 : e1552.diff ⟨10, by decide⟩ = e24245 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1531_10) (congrArg (Expr.smartMul e1531) derivative_101_10)).trans (by with_unfolding_all rfl)

theorem derivative_1553_10 : e1553.diff ⟨10, by decide⟩ = e24246 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1535_10) (congrArg (Expr.smartMul e1535) derivative_86_10)).trans (by with_unfolding_all rfl)

theorem derivative_1554_10 : e1554.diff ⟨10, by decide⟩ = e24247 := (congrArg Expr.smartNeg derivative_1553_10).trans (by with_unfolding_all rfl)

theorem derivative_1555_10 : e1555.diff ⟨10, by decide⟩ = e24248 := (congrArg₂ Expr.smartAdd derivative_1552_10 derivative_1554_10).trans (by with_unfolding_all rfl)

theorem derivative_1556_10 : e1556.diff ⟨10, by decide⟩ = e24251 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1555_10) (congrArg (Expr.smartMul e1555) derivative_120_10)).trans (by with_unfolding_all rfl)

theorem derivative_1557_10 : e1557.diff ⟨10, by decide⟩ = e24252 := (congrArg₂ Expr.smartAdd derivative_1551_10 derivative_1556_10).trans (by with_unfolding_all rfl)

theorem derivative_1558_10 : e1558.diff ⟨10, by decide⟩ = e24253 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1557_10) (congrArg (Expr.smartMul e1557) derivative_73_10)).trans (by with_unfolding_all rfl)

theorem derivative_1559_10 : e1559.diff ⟨10, by decide⟩ = e24254 := (congrArg₂ Expr.smartAdd derivative_1549_10 derivative_1558_10).trans (by with_unfolding_all rfl)

theorem derivative_1560_10 : e1560.diff ⟨10, by decide⟩ = e24257 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1557_10) (congrArg (Expr.smartMul e1557) derivative_121_10)).trans (by with_unfolding_all rfl)

theorem derivative_1561_10 : e1561.diff ⟨10, by decide⟩ = e24258 := (congrArg₂ Expr.smartAdd derivative_1560_10 derivative_1560_10).trans (by with_unfolding_all rfl)

theorem derivative_1562_10 : e1562.diff ⟨10, by decide⟩ = e24261 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e351) derivative_1561_10) (congrArg (Expr.smartMul e1561) derivative_351_10)).trans (by with_unfolding_all rfl)

theorem derivative_1563_10 : e1563.diff ⟨10, by decide⟩ = e24264 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e349) derivative_1562_10) (congrArg (Expr.smartMul e1562) derivative_349_10)).trans (by with_unfolding_all rfl)

theorem derivative_1564_10 : e1564.diff ⟨10, by decide⟩ = e24267 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1563_10) (congrArg (Expr.smartMul e1563) derivative_121_10)).trans (by with_unfolding_all rfl)

theorem derivative_1565_10 : e1565.diff ⟨10, by decide⟩ = e24270 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1557_10) (congrArg (Expr.smartMul e1557) derivative_147_10)).trans (by with_unfolding_all rfl)

theorem derivative_1566_10 : e1566.diff ⟨10, by decide⟩ = e24271 := (congrArg₂ Expr.smartAdd derivative_1564_10 derivative_1565_10).trans (by with_unfolding_all rfl)

theorem derivative_1567_10 : e1567.diff ⟨10, by decide⟩ = e24274 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1566_10) (congrArg (Expr.smartMul e1566) derivative_148_10)).trans (by with_unfolding_all rfl)

theorem derivative_1568_10 : e1568.diff ⟨10, by decide⟩ = e24275 := (congrArg₂ Expr.smartAdd derivative_1567_10 derivative_1567_10).trans (by with_unfolding_all rfl)

theorem derivative_1569_10 : e1569.diff ⟨10, by decide⟩ = e24276 := (congrArg Expr.smartNeg derivative_1568_10).trans (by with_unfolding_all rfl)

theorem derivative_1570_10 : e1570.diff ⟨10, by decide⟩ = e24279 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e346) derivative_1569_10) (congrArg (Expr.smartMul e1569) derivative_346_10)).trans (by with_unfolding_all rfl)

theorem derivative_1571_10 : e1571.diff ⟨10, by decide⟩ = e24282 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e344) derivative_1570_10) (congrArg (Expr.smartMul e1570) derivative_344_10)).trans (by with_unfolding_all rfl)

theorem derivative_1572_10 : e1572.diff ⟨10, by decide⟩ = e24285 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1571_10) (congrArg (Expr.smartMul e1571) derivative_183_10)).trans (by with_unfolding_all rfl)

theorem derivative_1573_10 : e1573.diff ⟨10, by decide⟩ = e24286 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1566_10) (congrArg (Expr.smartMul e1566) derivative_67_10)).trans (by with_unfolding_all rfl)

theorem derivative_1574_10 : e1574.diff ⟨10, by decide⟩ = e24289 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1573_10) (congrArg (Expr.smartMul e1573) derivative_184_10)).trans (by with_unfolding_all rfl)

theorem derivative_1575_10 : e1575.diff ⟨10, by decide⟩ = e24290 := (congrArg₂ Expr.smartAdd derivative_1572_10 derivative_1574_10).trans (by with_unfolding_all rfl)

theorem derivative_1576_10 : e1576.diff ⟨10, by decide⟩ = e24291 := (congrArg₂ Expr.smartAdd derivative_1559_10 derivative_1575_10).trans (by with_unfolding_all rfl)

theorem derivative_1577_10 : e1577.diff ⟨10, by decide⟩ = e24294 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1576_10) (congrArg (Expr.smartMul e1576) derivative_182_10)).trans (by with_unfolding_all rfl)

theorem derivative_1578_10 : e1578.diff ⟨10, by decide⟩ = e24295 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1570_10) (congrArg (Expr.smartMul e1570) derivative_158_10)).trans (by with_unfolding_all rfl)

theorem derivative_1579_10 : e1579.diff ⟨10, by decide⟩ = e24296 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1566_10) (congrArg (Expr.smartMul e1566) derivative_143_10)).trans (by with_unfolding_all rfl)

theorem derivative_1580_10 : e1580.diff ⟨10, by decide⟩ = e24297 := (congrArg Expr.smartNeg derivative_1579_10).trans (by with_unfolding_all rfl)

theorem derivative_1581_10 : e1581.diff ⟨10, by decide⟩ = e24298 := (congrArg₂ Expr.smartAdd derivative_1578_10 derivative_1580_10).trans (by with_unfolding_all rfl)

theorem derivative_1582_10 : e1582.diff ⟨10, by decide⟩ = e24301 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1581_10) (congrArg (Expr.smartMul e1581) derivative_168_10)).trans (by with_unfolding_all rfl)

theorem derivative_1583_10 : e1583.diff ⟨10, by decide⟩ = e24302 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1566_10) (congrArg (Expr.smartMul e1566) derivative_158_10)).trans (by with_unfolding_all rfl)

theorem derivative_1584_10 : e1584.diff ⟨10, by decide⟩ = e24303 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1570_10) (congrArg (Expr.smartMul e1570) derivative_143_10)).trans (by with_unfolding_all rfl)

theorem derivative_1585_10 : e1585.diff ⟨10, by decide⟩ = e24304 := (congrArg₂ Expr.smartAdd derivative_1583_10 derivative_1584_10).trans (by with_unfolding_all rfl)

theorem derivative_1586_10 : e1586.diff ⟨10, by decide⟩ = e24307 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1585_10) (congrArg (Expr.smartMul e1585) derivative_161_10)).trans (by with_unfolding_all rfl)

theorem derivative_1587_10 : e1587.diff ⟨10, by decide⟩ = e24308 := (congrArg₂ Expr.smartAdd derivative_1586_10 derivative_1586_10).trans (by with_unfolding_all rfl)

theorem derivative_1588_10 : e1588.diff ⟨10, by decide⟩ = e24309 := (congrArg Expr.smartNeg derivative_1587_10).trans (by with_unfolding_all rfl)

theorem derivative_1589_10 : e1589.diff ⟨10, by decide⟩ = e24312 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e383) derivative_1588_10) (congrArg (Expr.smartMul e1588) derivative_383_10)).trans (by with_unfolding_all rfl)

theorem derivative_1590_10 : e1590.diff ⟨10, by decide⟩ = e24313 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1589_10) (congrArg (Expr.smartMul e1589) derivative_158_10)).trans (by with_unfolding_all rfl)

theorem derivative_1591_10 : e1591.diff ⟨10, by decide⟩ = e24314 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1585_10) (congrArg (Expr.smartMul e1585) derivative_143_10)).trans (by with_unfolding_all rfl)

theorem derivative_1592_10 : e1592.diff ⟨10, by decide⟩ = e24315 := (congrArg₂ Expr.smartAdd derivative_1590_10 derivative_1591_10).trans (by with_unfolding_all rfl)

theorem derivative_1593_10 : e1593.diff ⟨10, by decide⟩ = e24318 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1592_10) (congrArg (Expr.smartMul e1592) derivative_172_10)).trans (by with_unfolding_all rfl)

theorem derivative_1594_10 : e1594.diff ⟨10, by decide⟩ = e24319 := (congrArg₂ Expr.smartAdd derivative_1582_10 derivative_1593_10).trans (by with_unfolding_all rfl)

theorem derivative_1595_10 : e1595.diff ⟨10, by decide⟩ = e24322 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e372) derivative_1594_10) (congrArg (Expr.smartMul e1594) derivative_372_10)).trans (by with_unfolding_all rfl)

theorem derivative_1596_10 : e1596.diff ⟨10, by decide⟩ = e24325 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1595_10) (congrArg (Expr.smartMul e1595) derivative_179_10)).trans (by with_unfolding_all rfl)

theorem derivative_1597_10 : e1597.diff ⟨10, by decide⟩ = e24328 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1589_10) (congrArg (Expr.smartMul e1589) derivative_154_10)).trans (by with_unfolding_all rfl)

theorem derivative_1598_10 : e1598.diff ⟨10, by decide⟩ = e24331 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1570_10) (congrArg (Expr.smartMul e1570) derivative_165_10)).trans (by with_unfolding_all rfl)

theorem derivative_1599_10 : e1599.diff ⟨10, by decide⟩ = e24332 := (congrArg₂ Expr.smartAdd derivative_1597_10 derivative_1598_10).trans (by with_unfolding_all rfl)

theorem derivative_1600_10 : e1600.diff ⟨10, by decide⟩ = e24335 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1599_10) (congrArg (Expr.smartMul e1599) derivative_181_10)).trans (by with_unfolding_all rfl)

theorem derivative_1601_10 : e1601.diff ⟨10, by decide⟩ = e24336 := (congrArg₂ Expr.smartAdd derivative_1596_10 derivative_1600_10).trans (by with_unfolding_all rfl)

theorem derivative_1602_10 : e1602.diff ⟨10, by decide⟩ = e24339 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1601_10) (congrArg (Expr.smartMul e1601) derivative_186_10)).trans (by with_unfolding_all rfl)

theorem derivative_1603_10 : e1603.diff ⟨10, by decide⟩ = e24340 := (congrArg₂ Expr.smartAdd derivative_1577_10 derivative_1602_10).trans (by with_unfolding_all rfl)

theorem derivative_1604_10 : e1604.diff ⟨10, by decide⟩ = e24343 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e407) derivative_1592_10) (congrArg (Expr.smartMul e1592) derivative_407_10)).trans (by with_unfolding_all rfl)

theorem derivative_1605_10 : e1605.diff ⟨10, by decide⟩ = e24346 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1604_10) (congrArg (Expr.smartMul e1604) derivative_176_10)).trans (by with_unfolding_all rfl)

theorem derivative_1606_10 : e1606.diff ⟨10, by decide⟩ = e24347 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1585_10) (congrArg (Expr.smartMul e1585) derivative_158_10)).trans (by with_unfolding_all rfl)

theorem derivative_1607_10 : e1607.diff ⟨10, by decide⟩ = e24348 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1589_10) (congrArg (Expr.smartMul e1589) derivative_143_10)).trans (by with_unfolding_all rfl)

theorem derivative_1608_10 : e1608.diff ⟨10, by decide⟩ = e24349 := (congrArg Expr.smartNeg derivative_1607_10).trans (by with_unfolding_all rfl)

theorem derivative_1609_10 : e1609.diff ⟨10, by decide⟩ = e24350 := (congrArg₂ Expr.smartAdd derivative_1606_10 derivative_1608_10).trans (by with_unfolding_all rfl)

theorem derivative_1610_10 : e1610.diff ⟨10, by decide⟩ = e24353 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1609_10) (congrArg (Expr.smartMul e1609) derivative_177_10)).trans (by with_unfolding_all rfl)

theorem derivative_1611_10 : e1611.diff ⟨10, by decide⟩ = e24354 := (congrArg₂ Expr.smartAdd derivative_1605_10 derivative_1610_10).trans (by with_unfolding_all rfl)

theorem derivative_1612_10 : e1612.diff ⟨10, by decide⟩ = e24355 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1611_10) (congrArg (Expr.smartMul e1611) derivative_188_10)).trans (by with_unfolding_all rfl)

theorem derivative_1613_10 : e1613.diff ⟨10, by decide⟩ = e24356 := (congrArg₂ Expr.smartAdd derivative_1603_10 derivative_1612_10).trans (by with_unfolding_all rfl)

theorem derivative_195_11 : e195.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_5_11).trans (by with_unfolding_all rfl)

theorem derivative_1445_11 : e1445.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e195) derivative_2_11) (congrArg (Expr.smartMul e2) derivative_195_11)).trans (by with_unfolding_all rfl)

theorem derivative_192_11 : e192.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_11) (congrArg (Expr.smartMul e6) derivative_6_11)).trans (by with_unfolding_all rfl)

theorem derivative_193_11 : e193.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e192 e192)))) derivative_192_11).trans (by with_unfolding_all rfl)

theorem derivative_194_11 : e194.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_193_11).trans (by with_unfolding_all rfl)

theorem derivative_1446_11 : e1446.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_1445_11) (congrArg (Expr.smartMul e1445) derivative_194_11)).trans (by with_unfolding_all rfl)

theorem derivative_1447_11 : e1447.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1446_11) (congrArg (Expr.smartMul e1446) derivative_5_11)).trans (by with_unfolding_all rfl)

theorem derivative_1448_11 : e1448.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_11) (congrArg (Expr.smartMul e2) derivative_6_11)).trans (by with_unfolding_all rfl)

theorem derivative_1449_11 : e1449.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1448_11) (congrArg (Expr.smartMul e1448) derivative_7_11)).trans (by with_unfolding_all rfl)

theorem derivative_1450_11 : e1450.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1447_11 derivative_1449_11).trans (by with_unfolding_all rfl)

theorem derivative_1451_11 : e1451.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1450_11) (congrArg (Expr.smartMul e1450) derivative_10_11)).trans (by with_unfolding_all rfl)

theorem derivative_1452_11 : e1452.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1450_11) (congrArg (Expr.smartMul e1450) derivative_8_11)).trans (by with_unfolding_all rfl)

theorem derivative_1453_11 : e1453.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1452_11 derivative_1452_11).trans (by with_unfolding_all rfl)

theorem derivative_204_11 : e204.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_11) (congrArg (Expr.smartMul e30) derivative_13_11)).trans (by with_unfolding_all rfl)

theorem derivative_205_11 : e205.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e204 e204)))) derivative_204_11).trans (by with_unfolding_all rfl)

theorem derivative_1454_11 : e1454.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e205) derivative_1453_11) (congrArg (Expr.smartMul e1453) derivative_205_11)).trans (by with_unfolding_all rfl)

theorem derivative_201_11 : e201.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_11) (congrArg (Expr.smartMul e30) derivative_30_11)).trans (by with_unfolding_all rfl)

theorem derivative_202_11 : e202.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e201 e201)))) derivative_201_11).trans (by with_unfolding_all rfl)

theorem derivative_203_11 : e203.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_202_11).trans (by with_unfolding_all rfl)

theorem derivative_1455_11 : e1455.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e203) derivative_1454_11) (congrArg (Expr.smartMul e1454) derivative_203_11)).trans (by with_unfolding_all rfl)

theorem derivative_1456_11 : e1456.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1455_11) (congrArg (Expr.smartMul e1455) derivative_8_11)).trans (by with_unfolding_all rfl)

theorem derivative_1457_11 : e1457.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1450_11) (congrArg (Expr.smartMul e1450) derivative_31_11)).trans (by with_unfolding_all rfl)

theorem derivative_1458_11 : e1458.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1456_11 derivative_1457_11).trans (by with_unfolding_all rfl)

theorem derivative_1459_11 : e1459.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1458_11) (congrArg (Expr.smartMul e1458) derivative_32_11)).trans (by with_unfolding_all rfl)

theorem derivative_1460_11 : e1460.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1459_11 derivative_1459_11).trans (by with_unfolding_all rfl)

theorem derivative_1461_11 : e1461.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1460_11).trans (by with_unfolding_all rfl)

theorem derivative_1462_11 : e1462.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e200) derivative_1461_11) (congrArg (Expr.smartMul e1461) derivative_200_11)).trans (by with_unfolding_all rfl)

theorem derivative_1463_11 : e1463.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e198) derivative_1462_11) (congrArg (Expr.smartMul e1462) derivative_198_11)).trans (by with_unfolding_all rfl)

theorem derivative_1464_11 : e1464.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1463_11) (congrArg (Expr.smartMul e1463) derivative_68_11)).trans (by with_unfolding_all rfl)

theorem derivative_1465_11 : e1465.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1458_11) (congrArg (Expr.smartMul e1458) derivative_67_11)).trans (by with_unfolding_all rfl)

theorem derivative_1466_11 : e1466.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1465_11) (congrArg (Expr.smartMul e1465) derivative_69_11)).trans (by with_unfolding_all rfl)

theorem derivative_1467_11 : e1467.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1464_11 derivative_1466_11).trans (by with_unfolding_all rfl)

theorem derivative_1468_11 : e1468.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1451_11 derivative_1467_11).trans (by with_unfolding_all rfl)

theorem derivative_1469_11 : e1469.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1468_11) (congrArg (Expr.smartMul e1468) derivative_66_11)).trans (by with_unfolding_all rfl)

theorem derivative_1470_11 : e1470.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1462_11) (congrArg (Expr.smartMul e1462) derivative_42_11)).trans (by with_unfolding_all rfl)

theorem derivative_1471_11 : e1471.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1458_11) (congrArg (Expr.smartMul e1458) derivative_26_11)).trans (by with_unfolding_all rfl)

theorem derivative_1472_11 : e1472.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1471_11).trans (by with_unfolding_all rfl)

theorem derivative_1473_11 : e1473.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1470_11 derivative_1472_11).trans (by with_unfolding_all rfl)

theorem derivative_1474_11 : e1474.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1473_11) (congrArg (Expr.smartMul e1473) derivative_52_11)).trans (by with_unfolding_all rfl)

theorem derivative_1475_11 : e1475.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1458_11) (congrArg (Expr.smartMul e1458) derivative_42_11)).trans (by with_unfolding_all rfl)

theorem derivative_1476_11 : e1476.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1462_11) (congrArg (Expr.smartMul e1462) derivative_26_11)).trans (by with_unfolding_all rfl)

theorem derivative_1477_11 : e1477.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1475_11 derivative_1476_11).trans (by with_unfolding_all rfl)

theorem derivative_1478_11 : e1478.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1477_11) (congrArg (Expr.smartMul e1477) derivative_45_11)).trans (by with_unfolding_all rfl)

theorem derivative_1479_11 : e1479.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1478_11 derivative_1478_11).trans (by with_unfolding_all rfl)

theorem derivative_1480_11 : e1480.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1479_11).trans (by with_unfolding_all rfl)

theorem derivative_1481_11 : e1481.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1480_11) (congrArg (Expr.smartMul e1480) derivative_227_11)).trans (by with_unfolding_all rfl)

theorem derivative_1482_11 : e1482.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1481_11) (congrArg (Expr.smartMul e1481) derivative_42_11)).trans (by with_unfolding_all rfl)

theorem derivative_1483_11 : e1483.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1477_11) (congrArg (Expr.smartMul e1477) derivative_26_11)).trans (by with_unfolding_all rfl)

theorem derivative_1484_11 : e1484.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1482_11 derivative_1483_11).trans (by with_unfolding_all rfl)

theorem derivative_1485_11 : e1485.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1484_11) (congrArg (Expr.smartMul e1484) derivative_56_11)).trans (by with_unfolding_all rfl)

theorem derivative_1486_11 : e1486.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1474_11 derivative_1485_11).trans (by with_unfolding_all rfl)

theorem derivative_1487_11 : e1487.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e208) derivative_1486_11) (congrArg (Expr.smartMul e1486) derivative_208_11)).trans (by with_unfolding_all rfl)

theorem derivative_1488_11 : e1488.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1487_11) (congrArg (Expr.smartMul e1487) derivative_63_11)).trans (by with_unfolding_all rfl)

theorem derivative_1489_11 : e1489.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1481_11) (congrArg (Expr.smartMul e1481) derivative_38_11)).trans (by with_unfolding_all rfl)

theorem derivative_1490_11 : e1490.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1462_11) (congrArg (Expr.smartMul e1462) derivative_49_11)).trans (by with_unfolding_all rfl)

theorem derivative_1491_11 : e1491.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1489_11 derivative_1490_11).trans (by with_unfolding_all rfl)

theorem derivative_1492_11 : e1492.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1491_11) (congrArg (Expr.smartMul e1491) derivative_65_11)).trans (by with_unfolding_all rfl)

theorem derivative_1493_11 : e1493.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1488_11 derivative_1492_11).trans (by with_unfolding_all rfl)

theorem derivative_1494_11 : e1494.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1493_11) (congrArg (Expr.smartMul e1493) derivative_71_11)).trans (by with_unfolding_all rfl)

theorem derivative_1495_11 : e1495.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1469_11 derivative_1494_11).trans (by with_unfolding_all rfl)

theorem derivative_1496_11 : e1496.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1484_11) (congrArg (Expr.smartMul e1484) derivative_251_11)).trans (by with_unfolding_all rfl)

theorem derivative_1497_11 : e1497.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1496_11) (congrArg (Expr.smartMul e1496) derivative_60_11)).trans (by with_unfolding_all rfl)

theorem derivative_1498_11 : e1498.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1477_11) (congrArg (Expr.smartMul e1477) derivative_42_11)).trans (by with_unfolding_all rfl)

theorem derivative_1499_11 : e1499.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1481_11) (congrArg (Expr.smartMul e1481) derivative_26_11)).trans (by with_unfolding_all rfl)

theorem derivative_1500_11 : e1500.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1499_11).trans (by with_unfolding_all rfl)

theorem derivative_1501_11 : e1501.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1498_11 derivative_1500_11).trans (by with_unfolding_all rfl)

theorem derivative_1502_11 : e1502.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1501_11) (congrArg (Expr.smartMul e1501) derivative_61_11)).trans (by with_unfolding_all rfl)

theorem derivative_1503_11 : e1503.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1497_11 derivative_1502_11).trans (by with_unfolding_all rfl)

theorem derivative_1504_11 : e1504.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1503_11) (congrArg (Expr.smartMul e1503) derivative_73_11)).trans (by with_unfolding_all rfl)

theorem derivative_1505_11 : e1505.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1495_11 derivative_1504_11).trans (by with_unfolding_all rfl)

theorem derivative_1506_11 : e1506.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1503_11) (congrArg (Expr.smartMul e1503) derivative_62_11)).trans (by with_unfolding_all rfl)

theorem derivative_1507_11 : e1507.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1506_11 derivative_1506_11).trans (by with_unfolding_all rfl)

theorem derivative_1508_11 : e1508.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e275) derivative_1507_11) (congrArg (Expr.smartMul e1507) derivative_275_11)).trans (by with_unfolding_all rfl)

theorem derivative_1509_11 : e1509.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e273) derivative_1508_11) (congrArg (Expr.smartMul e1508) derivative_273_11)).trans (by with_unfolding_all rfl)

theorem derivative_1510_11 : e1510.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1509_11) (congrArg (Expr.smartMul e1509) derivative_62_11)).trans (by with_unfolding_all rfl)

theorem derivative_1511_11 : e1511.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1503_11) (congrArg (Expr.smartMul e1503) derivative_90_11)).trans (by with_unfolding_all rfl)

theorem derivative_1512_11 : e1512.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1510_11 derivative_1511_11).trans (by with_unfolding_all rfl)

theorem derivative_1513_11 : e1513.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1512_11) (congrArg (Expr.smartMul e1512) derivative_91_11)).trans (by with_unfolding_all rfl)

theorem derivative_1514_11 : e1514.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1513_11 derivative_1513_11).trans (by with_unfolding_all rfl)

theorem derivative_1515_11 : e1515.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1514_11).trans (by with_unfolding_all rfl)

theorem derivative_1516_11 : e1516.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e270) derivative_1515_11) (congrArg (Expr.smartMul e1515) derivative_270_11)).trans (by with_unfolding_all rfl)

theorem derivative_1517_11 : e1517.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e268) derivative_1516_11) (congrArg (Expr.smartMul e1516) derivative_268_11)).trans (by with_unfolding_all rfl)

theorem derivative_1518_11 : e1518.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1517_11) (congrArg (Expr.smartMul e1517) derivative_126_11)).trans (by with_unfolding_all rfl)

theorem derivative_1519_11 : e1519.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1512_11) (congrArg (Expr.smartMul e1512) derivative_67_11)).trans (by with_unfolding_all rfl)

theorem derivative_1520_11 : e1520.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1519_11) (congrArg (Expr.smartMul e1519) derivative_127_11)).trans (by with_unfolding_all rfl)

theorem derivative_1521_11 : e1521.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1518_11 derivative_1520_11).trans (by with_unfolding_all rfl)

theorem derivative_1522_11 : e1522.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1505_11 derivative_1521_11).trans (by with_unfolding_all rfl)

theorem derivative_1523_11 : e1523.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1522_11) (congrArg (Expr.smartMul e1522) derivative_125_11)).trans (by with_unfolding_all rfl)

theorem derivative_1524_11 : e1524.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1516_11) (congrArg (Expr.smartMul e1516) derivative_101_11)).trans (by with_unfolding_all rfl)

theorem derivative_1525_11 : e1525.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1512_11) (congrArg (Expr.smartMul e1512) derivative_86_11)).trans (by with_unfolding_all rfl)

theorem derivative_1526_11 : e1526.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1525_11).trans (by with_unfolding_all rfl)

theorem derivative_1527_11 : e1527.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1524_11 derivative_1526_11).trans (by with_unfolding_all rfl)

theorem derivative_1528_11 : e1528.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1527_11) (congrArg (Expr.smartMul e1527) derivative_111_11)).trans (by with_unfolding_all rfl)

theorem derivative_1529_11 : e1529.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1512_11) (congrArg (Expr.smartMul e1512) derivative_101_11)).trans (by with_unfolding_all rfl)

theorem derivative_1530_11 : e1530.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1516_11) (congrArg (Expr.smartMul e1516) derivative_86_11)).trans (by with_unfolding_all rfl)

theorem derivative_1531_11 : e1531.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1529_11 derivative_1530_11).trans (by with_unfolding_all rfl)

theorem derivative_1532_11 : e1532.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1531_11) (congrArg (Expr.smartMul e1531) derivative_104_11)).trans (by with_unfolding_all rfl)

theorem derivative_1533_11 : e1533.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1532_11 derivative_1532_11).trans (by with_unfolding_all rfl)

theorem derivative_1534_11 : e1534.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1533_11).trans (by with_unfolding_all rfl)

theorem derivative_1535_11 : e1535.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e307) derivative_1534_11) (congrArg (Expr.smartMul e1534) derivative_307_11)).trans (by with_unfolding_all rfl)

theorem derivative_1536_11 : e1536.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1535_11) (congrArg (Expr.smartMul e1535) derivative_101_11)).trans (by with_unfolding_all rfl)

theorem derivative_1537_11 : e1537.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1531_11) (congrArg (Expr.smartMul e1531) derivative_86_11)).trans (by with_unfolding_all rfl)

theorem derivative_1538_11 : e1538.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1536_11 derivative_1537_11).trans (by with_unfolding_all rfl)

theorem derivative_1539_11 : e1539.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1538_11) (congrArg (Expr.smartMul e1538) derivative_115_11)).trans (by with_unfolding_all rfl)

theorem derivative_1540_11 : e1540.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1528_11 derivative_1539_11).trans (by with_unfolding_all rfl)

theorem derivative_1541_11 : e1541.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e296) derivative_1540_11) (congrArg (Expr.smartMul e1540) derivative_296_11)).trans (by with_unfolding_all rfl)

theorem derivative_1542_11 : e1542.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1541_11) (congrArg (Expr.smartMul e1541) derivative_122_11)).trans (by with_unfolding_all rfl)

theorem derivative_1543_11 : e1543.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1535_11) (congrArg (Expr.smartMul e1535) derivative_97_11)).trans (by with_unfolding_all rfl)

theorem derivative_1544_11 : e1544.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1516_11) (congrArg (Expr.smartMul e1516) derivative_108_11)).trans (by with_unfolding_all rfl)

theorem derivative_1545_11 : e1545.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1543_11 derivative_1544_11).trans (by with_unfolding_all rfl)

theorem derivative_1546_11 : e1546.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1545_11) (congrArg (Expr.smartMul e1545) derivative_124_11)).trans (by with_unfolding_all rfl)

theorem derivative_1547_11 : e1547.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1542_11 derivative_1546_11).trans (by with_unfolding_all rfl)

theorem derivative_1548_11 : e1548.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1547_11) (congrArg (Expr.smartMul e1547) derivative_129_11)).trans (by with_unfolding_all rfl)

theorem derivative_1549_11 : e1549.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1523_11 derivative_1548_11).trans (by with_unfolding_all rfl)

theorem derivative_1550_11 : e1550.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e331) derivative_1538_11) (congrArg (Expr.smartMul e1538) derivative_331_11)).trans (by with_unfolding_all rfl)

theorem derivative_1551_11 : e1551.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1550_11) (congrArg (Expr.smartMul e1550) derivative_119_11)).trans (by with_unfolding_all rfl)

theorem derivative_1552_11 : e1552.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1531_11) (congrArg (Expr.smartMul e1531) derivative_101_11)).trans (by with_unfolding_all rfl)

theorem derivative_1553_11 : e1553.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1535_11) (congrArg (Expr.smartMul e1535) derivative_86_11)).trans (by with_unfolding_all rfl)

theorem derivative_1554_11 : e1554.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1553_11).trans (by with_unfolding_all rfl)

theorem derivative_1555_11 : e1555.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1552_11 derivative_1554_11).trans (by with_unfolding_all rfl)

theorem derivative_1556_11 : e1556.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1555_11) (congrArg (Expr.smartMul e1555) derivative_120_11)).trans (by with_unfolding_all rfl)

theorem derivative_1557_11 : e1557.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1551_11 derivative_1556_11).trans (by with_unfolding_all rfl)

theorem derivative_1558_11 : e1558.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1557_11) (congrArg (Expr.smartMul e1557) derivative_73_11)).trans (by with_unfolding_all rfl)

theorem derivative_1559_11 : e1559.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1549_11 derivative_1558_11).trans (by with_unfolding_all rfl)

theorem derivative_1560_11 : e1560.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1557_11) (congrArg (Expr.smartMul e1557) derivative_121_11)).trans (by with_unfolding_all rfl)

theorem derivative_1561_11 : e1561.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1560_11 derivative_1560_11).trans (by with_unfolding_all rfl)

theorem derivative_1562_11 : e1562.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e351) derivative_1561_11) (congrArg (Expr.smartMul e1561) derivative_351_11)).trans (by with_unfolding_all rfl)

theorem derivative_1563_11 : e1563.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e349) derivative_1562_11) (congrArg (Expr.smartMul e1562) derivative_349_11)).trans (by with_unfolding_all rfl)

theorem derivative_1564_11 : e1564.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1563_11) (congrArg (Expr.smartMul e1563) derivative_121_11)).trans (by with_unfolding_all rfl)

theorem derivative_1565_11 : e1565.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1557_11) (congrArg (Expr.smartMul e1557) derivative_147_11)).trans (by with_unfolding_all rfl)

theorem derivative_1566_11 : e1566.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1564_11 derivative_1565_11).trans (by with_unfolding_all rfl)

theorem derivative_1567_11 : e1567.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1566_11) (congrArg (Expr.smartMul e1566) derivative_148_11)).trans (by with_unfolding_all rfl)

theorem derivative_1568_11 : e1568.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1567_11 derivative_1567_11).trans (by with_unfolding_all rfl)

theorem derivative_1569_11 : e1569.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1568_11).trans (by with_unfolding_all rfl)

theorem derivative_1570_11 : e1570.diff ⟨11, by decide⟩ = e24357 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e346) derivative_1569_11) (congrArg (Expr.smartMul e1569) derivative_346_11)).trans (by with_unfolding_all rfl)

theorem derivative_1571_11 : e1571.diff ⟨11, by decide⟩ = e24360 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e344) derivative_1570_11) (congrArg (Expr.smartMul e1570) derivative_344_11)).trans (by with_unfolding_all rfl)

theorem derivative_1572_11 : e1572.diff ⟨11, by decide⟩ = e24361 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1571_11) (congrArg (Expr.smartMul e1571) derivative_183_11)).trans (by with_unfolding_all rfl)

theorem derivative_1573_11 : e1573.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1566_11) (congrArg (Expr.smartMul e1566) derivative_67_11)).trans (by with_unfolding_all rfl)

theorem derivative_1574_11 : e1574.diff ⟨11, by decide⟩ = e24362 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1573_11) (congrArg (Expr.smartMul e1573) derivative_184_11)).trans (by with_unfolding_all rfl)

theorem derivative_1575_11 : e1575.diff ⟨11, by decide⟩ = e24363 := (congrArg₂ Expr.smartAdd derivative_1572_11 derivative_1574_11).trans (by with_unfolding_all rfl)

theorem derivative_1576_11 : e1576.diff ⟨11, by decide⟩ = e24363 := (congrArg₂ Expr.smartAdd derivative_1559_11 derivative_1575_11).trans (by with_unfolding_all rfl)

theorem derivative_1577_11 : e1577.diff ⟨11, by decide⟩ = e24366 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1576_11) (congrArg (Expr.smartMul e1576) derivative_182_11)).trans (by with_unfolding_all rfl)

theorem derivative_1578_11 : e1578.diff ⟨11, by decide⟩ = e24367 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1570_11) (congrArg (Expr.smartMul e1570) derivative_158_11)).trans (by with_unfolding_all rfl)

theorem derivative_1579_11 : e1579.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1566_11) (congrArg (Expr.smartMul e1566) derivative_143_11)).trans (by with_unfolding_all rfl)

theorem derivative_1580_11 : e1580.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1579_11).trans (by with_unfolding_all rfl)

theorem derivative_1581_11 : e1581.diff ⟨11, by decide⟩ = e24367 := (congrArg₂ Expr.smartAdd derivative_1578_11 derivative_1580_11).trans (by with_unfolding_all rfl)

theorem derivative_1582_11 : e1582.diff ⟨11, by decide⟩ = e24370 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1581_11) (congrArg (Expr.smartMul e1581) derivative_168_11)).trans (by with_unfolding_all rfl)

theorem derivative_1583_11 : e1583.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1566_11) (congrArg (Expr.smartMul e1566) derivative_158_11)).trans (by with_unfolding_all rfl)

theorem derivative_1584_11 : e1584.diff ⟨11, by decide⟩ = e24371 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1570_11) (congrArg (Expr.smartMul e1570) derivative_143_11)).trans (by with_unfolding_all rfl)

theorem derivative_1585_11 : e1585.diff ⟨11, by decide⟩ = e24371 := (congrArg₂ Expr.smartAdd derivative_1583_11 derivative_1584_11).trans (by with_unfolding_all rfl)

theorem derivative_1586_11 : e1586.diff ⟨11, by decide⟩ = e24374 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1585_11) (congrArg (Expr.smartMul e1585) derivative_161_11)).trans (by with_unfolding_all rfl)

theorem derivative_1587_11 : e1587.diff ⟨11, by decide⟩ = e24375 := (congrArg₂ Expr.smartAdd derivative_1586_11 derivative_1586_11).trans (by with_unfolding_all rfl)

theorem derivative_1588_11 : e1588.diff ⟨11, by decide⟩ = e24376 := (congrArg Expr.smartNeg derivative_1587_11).trans (by with_unfolding_all rfl)

theorem derivative_1589_11 : e1589.diff ⟨11, by decide⟩ = e24379 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e383) derivative_1588_11) (congrArg (Expr.smartMul e1588) derivative_383_11)).trans (by with_unfolding_all rfl)

theorem derivative_1590_11 : e1590.diff ⟨11, by decide⟩ = e24380 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1589_11) (congrArg (Expr.smartMul e1589) derivative_158_11)).trans (by with_unfolding_all rfl)

theorem derivative_1591_11 : e1591.diff ⟨11, by decide⟩ = e24381 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1585_11) (congrArg (Expr.smartMul e1585) derivative_143_11)).trans (by with_unfolding_all rfl)

theorem derivative_1592_11 : e1592.diff ⟨11, by decide⟩ = e24382 := (congrArg₂ Expr.smartAdd derivative_1590_11 derivative_1591_11).trans (by with_unfolding_all rfl)

theorem derivative_1593_11 : e1593.diff ⟨11, by decide⟩ = e24385 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1592_11) (congrArg (Expr.smartMul e1592) derivative_172_11)).trans (by with_unfolding_all rfl)

theorem derivative_1594_11 : e1594.diff ⟨11, by decide⟩ = e24386 := (congrArg₂ Expr.smartAdd derivative_1582_11 derivative_1593_11).trans (by with_unfolding_all rfl)

theorem derivative_1595_11 : e1595.diff ⟨11, by decide⟩ = e24389 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e372) derivative_1594_11) (congrArg (Expr.smartMul e1594) derivative_372_11)).trans (by with_unfolding_all rfl)

theorem derivative_1596_11 : e1596.diff ⟨11, by decide⟩ = e24392 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1595_11) (congrArg (Expr.smartMul e1595) derivative_179_11)).trans (by with_unfolding_all rfl)

theorem derivative_1597_11 : e1597.diff ⟨11, by decide⟩ = e24395 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1589_11) (congrArg (Expr.smartMul e1589) derivative_154_11)).trans (by with_unfolding_all rfl)

theorem derivative_1598_11 : e1598.diff ⟨11, by decide⟩ = e24398 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1570_11) (congrArg (Expr.smartMul e1570) derivative_165_11)).trans (by with_unfolding_all rfl)

theorem derivative_1599_11 : e1599.diff ⟨11, by decide⟩ = e24399 := (congrArg₂ Expr.smartAdd derivative_1597_11 derivative_1598_11).trans (by with_unfolding_all rfl)

theorem derivative_1600_11 : e1600.diff ⟨11, by decide⟩ = e24402 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1599_11) (congrArg (Expr.smartMul e1599) derivative_181_11)).trans (by with_unfolding_all rfl)

theorem derivative_1601_11 : e1601.diff ⟨11, by decide⟩ = e24403 := (congrArg₂ Expr.smartAdd derivative_1596_11 derivative_1600_11).trans (by with_unfolding_all rfl)

theorem derivative_1602_11 : e1602.diff ⟨11, by decide⟩ = e24406 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1601_11) (congrArg (Expr.smartMul e1601) derivative_186_11)).trans (by with_unfolding_all rfl)

theorem derivative_1603_11 : e1603.diff ⟨11, by decide⟩ = e24407 := (congrArg₂ Expr.smartAdd derivative_1577_11 derivative_1602_11).trans (by with_unfolding_all rfl)

theorem derivative_1604_11 : e1604.diff ⟨11, by decide⟩ = e24410 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e407) derivative_1592_11) (congrArg (Expr.smartMul e1592) derivative_407_11)).trans (by with_unfolding_all rfl)

theorem derivative_1605_11 : e1605.diff ⟨11, by decide⟩ = e24413 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1604_11) (congrArg (Expr.smartMul e1604) derivative_176_11)).trans (by with_unfolding_all rfl)

theorem derivative_1606_11 : e1606.diff ⟨11, by decide⟩ = e24414 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1585_11) (congrArg (Expr.smartMul e1585) derivative_158_11)).trans (by with_unfolding_all rfl)

theorem derivative_1607_11 : e1607.diff ⟨11, by decide⟩ = e24415 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1589_11) (congrArg (Expr.smartMul e1589) derivative_143_11)).trans (by with_unfolding_all rfl)

theorem derivative_1608_11 : e1608.diff ⟨11, by decide⟩ = e24416 := (congrArg Expr.smartNeg derivative_1607_11).trans (by with_unfolding_all rfl)

theorem derivative_1609_11 : e1609.diff ⟨11, by decide⟩ = e24417 := (congrArg₂ Expr.smartAdd derivative_1606_11 derivative_1608_11).trans (by with_unfolding_all rfl)

theorem derivative_1610_11 : e1610.diff ⟨11, by decide⟩ = e24420 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1609_11) (congrArg (Expr.smartMul e1609) derivative_177_11)).trans (by with_unfolding_all rfl)

theorem derivative_1611_11 : e1611.diff ⟨11, by decide⟩ = e24421 := (congrArg₂ Expr.smartAdd derivative_1605_11 derivative_1610_11).trans (by with_unfolding_all rfl)

theorem derivative_1612_11 : e1612.diff ⟨11, by decide⟩ = e24422 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1611_11) (congrArg (Expr.smartMul e1611) derivative_188_11)).trans (by with_unfolding_all rfl)

theorem derivative_1613_11 : e1613.diff ⟨11, by decide⟩ = e24423 := (congrArg₂ Expr.smartAdd derivative_1603_11 derivative_1612_11).trans (by with_unfolding_all rfl)

theorem derivative_195_12 : e195.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_5_12).trans (by with_unfolding_all rfl)

theorem derivative_1445_12 : e1445.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e195) derivative_2_12) (congrArg (Expr.smartMul e2) derivative_195_12)).trans (by with_unfolding_all rfl)

theorem derivative_192_12 : e192.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_12) (congrArg (Expr.smartMul e6) derivative_6_12)).trans (by with_unfolding_all rfl)

theorem derivative_193_12 : e193.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e192 e192)))) derivative_192_12).trans (by with_unfolding_all rfl)

theorem derivative_194_12 : e194.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_193_12).trans (by with_unfolding_all rfl)

theorem derivative_1446_12 : e1446.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_1445_12) (congrArg (Expr.smartMul e1445) derivative_194_12)).trans (by with_unfolding_all rfl)

theorem derivative_1447_12 : e1447.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1446_12) (congrArg (Expr.smartMul e1446) derivative_5_12)).trans (by with_unfolding_all rfl)

theorem derivative_1448_12 : e1448.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_12) (congrArg (Expr.smartMul e2) derivative_6_12)).trans (by with_unfolding_all rfl)

theorem derivative_1449_12 : e1449.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1448_12) (congrArg (Expr.smartMul e1448) derivative_7_12)).trans (by with_unfolding_all rfl)

theorem derivative_1450_12 : e1450.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1447_12 derivative_1449_12).trans (by with_unfolding_all rfl)

theorem derivative_1451_12 : e1451.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1450_12) (congrArg (Expr.smartMul e1450) derivative_10_12)).trans (by with_unfolding_all rfl)

theorem derivative_1452_12 : e1452.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1450_12) (congrArg (Expr.smartMul e1450) derivative_8_12)).trans (by with_unfolding_all rfl)

theorem derivative_1453_12 : e1453.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1452_12 derivative_1452_12).trans (by with_unfolding_all rfl)

theorem derivative_204_12 : e204.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_12) (congrArg (Expr.smartMul e30) derivative_13_12)).trans (by with_unfolding_all rfl)

theorem derivative_205_12 : e205.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e204 e204)))) derivative_204_12).trans (by with_unfolding_all rfl)

theorem derivative_1454_12 : e1454.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e205) derivative_1453_12) (congrArg (Expr.smartMul e1453) derivative_205_12)).trans (by with_unfolding_all rfl)

theorem derivative_201_12 : e201.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_12) (congrArg (Expr.smartMul e30) derivative_30_12)).trans (by with_unfolding_all rfl)

theorem derivative_202_12 : e202.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e201 e201)))) derivative_201_12).trans (by with_unfolding_all rfl)

theorem derivative_203_12 : e203.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_202_12).trans (by with_unfolding_all rfl)

theorem derivative_1455_12 : e1455.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e203) derivative_1454_12) (congrArg (Expr.smartMul e1454) derivative_203_12)).trans (by with_unfolding_all rfl)

theorem derivative_1456_12 : e1456.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1455_12) (congrArg (Expr.smartMul e1455) derivative_8_12)).trans (by with_unfolding_all rfl)

theorem derivative_1457_12 : e1457.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1450_12) (congrArg (Expr.smartMul e1450) derivative_31_12)).trans (by with_unfolding_all rfl)

theorem derivative_1458_12 : e1458.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1456_12 derivative_1457_12).trans (by with_unfolding_all rfl)

theorem derivative_1459_12 : e1459.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1458_12) (congrArg (Expr.smartMul e1458) derivative_32_12)).trans (by with_unfolding_all rfl)

theorem derivative_1460_12 : e1460.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1459_12 derivative_1459_12).trans (by with_unfolding_all rfl)

theorem derivative_1461_12 : e1461.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1460_12).trans (by with_unfolding_all rfl)

theorem derivative_1462_12 : e1462.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e200) derivative_1461_12) (congrArg (Expr.smartMul e1461) derivative_200_12)).trans (by with_unfolding_all rfl)

theorem derivative_1463_12 : e1463.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e198) derivative_1462_12) (congrArg (Expr.smartMul e1462) derivative_198_12)).trans (by with_unfolding_all rfl)

theorem derivative_1464_12 : e1464.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1463_12) (congrArg (Expr.smartMul e1463) derivative_68_12)).trans (by with_unfolding_all rfl)

theorem derivative_1465_12 : e1465.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1458_12) (congrArg (Expr.smartMul e1458) derivative_67_12)).trans (by with_unfolding_all rfl)

theorem derivative_1466_12 : e1466.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1465_12) (congrArg (Expr.smartMul e1465) derivative_69_12)).trans (by with_unfolding_all rfl)

theorem derivative_1467_12 : e1467.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1464_12 derivative_1466_12).trans (by with_unfolding_all rfl)

theorem derivative_1468_12 : e1468.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1451_12 derivative_1467_12).trans (by with_unfolding_all rfl)

theorem derivative_1469_12 : e1469.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1468_12) (congrArg (Expr.smartMul e1468) derivative_66_12)).trans (by with_unfolding_all rfl)

theorem derivative_1470_12 : e1470.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1462_12) (congrArg (Expr.smartMul e1462) derivative_42_12)).trans (by with_unfolding_all rfl)

theorem derivative_1471_12 : e1471.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1458_12) (congrArg (Expr.smartMul e1458) derivative_26_12)).trans (by with_unfolding_all rfl)

theorem derivative_1472_12 : e1472.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1471_12).trans (by with_unfolding_all rfl)

theorem derivative_1473_12 : e1473.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1470_12 derivative_1472_12).trans (by with_unfolding_all rfl)

theorem derivative_1474_12 : e1474.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1473_12) (congrArg (Expr.smartMul e1473) derivative_52_12)).trans (by with_unfolding_all rfl)

theorem derivative_1475_12 : e1475.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1458_12) (congrArg (Expr.smartMul e1458) derivative_42_12)).trans (by with_unfolding_all rfl)

theorem derivative_1476_12 : e1476.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1462_12) (congrArg (Expr.smartMul e1462) derivative_26_12)).trans (by with_unfolding_all rfl)

theorem derivative_1477_12 : e1477.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1475_12 derivative_1476_12).trans (by with_unfolding_all rfl)

theorem derivative_1478_12 : e1478.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1477_12) (congrArg (Expr.smartMul e1477) derivative_45_12)).trans (by with_unfolding_all rfl)

theorem derivative_1479_12 : e1479.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1478_12 derivative_1478_12).trans (by with_unfolding_all rfl)

theorem derivative_1480_12 : e1480.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1479_12).trans (by with_unfolding_all rfl)

theorem derivative_1481_12 : e1481.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1480_12) (congrArg (Expr.smartMul e1480) derivative_227_12)).trans (by with_unfolding_all rfl)

theorem derivative_1482_12 : e1482.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1481_12) (congrArg (Expr.smartMul e1481) derivative_42_12)).trans (by with_unfolding_all rfl)

theorem derivative_1483_12 : e1483.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1477_12) (congrArg (Expr.smartMul e1477) derivative_26_12)).trans (by with_unfolding_all rfl)

theorem derivative_1484_12 : e1484.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1482_12 derivative_1483_12).trans (by with_unfolding_all rfl)

theorem derivative_1485_12 : e1485.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1484_12) (congrArg (Expr.smartMul e1484) derivative_56_12)).trans (by with_unfolding_all rfl)

theorem derivative_1486_12 : e1486.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1474_12 derivative_1485_12).trans (by with_unfolding_all rfl)

theorem derivative_1487_12 : e1487.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e208) derivative_1486_12) (congrArg (Expr.smartMul e1486) derivative_208_12)).trans (by with_unfolding_all rfl)

theorem derivative_1488_12 : e1488.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1487_12) (congrArg (Expr.smartMul e1487) derivative_63_12)).trans (by with_unfolding_all rfl)

theorem derivative_1489_12 : e1489.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1481_12) (congrArg (Expr.smartMul e1481) derivative_38_12)).trans (by with_unfolding_all rfl)

theorem derivative_1490_12 : e1490.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1462_12) (congrArg (Expr.smartMul e1462) derivative_49_12)).trans (by with_unfolding_all rfl)

theorem derivative_1491_12 : e1491.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1489_12 derivative_1490_12).trans (by with_unfolding_all rfl)

theorem derivative_1492_12 : e1492.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1491_12) (congrArg (Expr.smartMul e1491) derivative_65_12)).trans (by with_unfolding_all rfl)

theorem derivative_1493_12 : e1493.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1488_12 derivative_1492_12).trans (by with_unfolding_all rfl)

theorem derivative_1494_12 : e1494.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1493_12) (congrArg (Expr.smartMul e1493) derivative_71_12)).trans (by with_unfolding_all rfl)

theorem derivative_1495_12 : e1495.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1469_12 derivative_1494_12).trans (by with_unfolding_all rfl)

theorem derivative_1496_12 : e1496.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1484_12) (congrArg (Expr.smartMul e1484) derivative_251_12)).trans (by with_unfolding_all rfl)

theorem derivative_1497_12 : e1497.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1496_12) (congrArg (Expr.smartMul e1496) derivative_60_12)).trans (by with_unfolding_all rfl)

theorem derivative_1498_12 : e1498.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1477_12) (congrArg (Expr.smartMul e1477) derivative_42_12)).trans (by with_unfolding_all rfl)

theorem derivative_1499_12 : e1499.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1481_12) (congrArg (Expr.smartMul e1481) derivative_26_12)).trans (by with_unfolding_all rfl)

theorem derivative_1500_12 : e1500.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1499_12).trans (by with_unfolding_all rfl)

theorem derivative_1501_12 : e1501.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1498_12 derivative_1500_12).trans (by with_unfolding_all rfl)

theorem derivative_1502_12 : e1502.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1501_12) (congrArg (Expr.smartMul e1501) derivative_61_12)).trans (by with_unfolding_all rfl)

theorem derivative_1503_12 : e1503.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1497_12 derivative_1502_12).trans (by with_unfolding_all rfl)

theorem derivative_1504_12 : e1504.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1503_12) (congrArg (Expr.smartMul e1503) derivative_73_12)).trans (by with_unfolding_all rfl)

theorem derivative_1505_12 : e1505.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1495_12 derivative_1504_12).trans (by with_unfolding_all rfl)

theorem derivative_1506_12 : e1506.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1503_12) (congrArg (Expr.smartMul e1503) derivative_62_12)).trans (by with_unfolding_all rfl)

theorem derivative_1507_12 : e1507.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1506_12 derivative_1506_12).trans (by with_unfolding_all rfl)

theorem derivative_1508_12 : e1508.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e275) derivative_1507_12) (congrArg (Expr.smartMul e1507) derivative_275_12)).trans (by with_unfolding_all rfl)

theorem derivative_1509_12 : e1509.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e273) derivative_1508_12) (congrArg (Expr.smartMul e1508) derivative_273_12)).trans (by with_unfolding_all rfl)

theorem derivative_1510_12 : e1510.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1509_12) (congrArg (Expr.smartMul e1509) derivative_62_12)).trans (by with_unfolding_all rfl)

theorem derivative_1511_12 : e1511.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1503_12) (congrArg (Expr.smartMul e1503) derivative_90_12)).trans (by with_unfolding_all rfl)

theorem derivative_1512_12 : e1512.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1510_12 derivative_1511_12).trans (by with_unfolding_all rfl)

theorem derivative_1513_12 : e1513.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1512_12) (congrArg (Expr.smartMul e1512) derivative_91_12)).trans (by with_unfolding_all rfl)

theorem derivative_1514_12 : e1514.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1513_12 derivative_1513_12).trans (by with_unfolding_all rfl)

theorem derivative_1515_12 : e1515.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1514_12).trans (by with_unfolding_all rfl)

theorem derivative_1516_12 : e1516.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e270) derivative_1515_12) (congrArg (Expr.smartMul e1515) derivative_270_12)).trans (by with_unfolding_all rfl)

theorem derivative_1517_12 : e1517.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e268) derivative_1516_12) (congrArg (Expr.smartMul e1516) derivative_268_12)).trans (by with_unfolding_all rfl)

theorem derivative_1518_12 : e1518.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1517_12) (congrArg (Expr.smartMul e1517) derivative_126_12)).trans (by with_unfolding_all rfl)

theorem derivative_1519_12 : e1519.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1512_12) (congrArg (Expr.smartMul e1512) derivative_67_12)).trans (by with_unfolding_all rfl)

theorem derivative_1520_12 : e1520.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1519_12) (congrArg (Expr.smartMul e1519) derivative_127_12)).trans (by with_unfolding_all rfl)

theorem derivative_1521_12 : e1521.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1518_12 derivative_1520_12).trans (by with_unfolding_all rfl)

theorem derivative_1522_12 : e1522.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1505_12 derivative_1521_12).trans (by with_unfolding_all rfl)

theorem derivative_1523_12 : e1523.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1522_12) (congrArg (Expr.smartMul e1522) derivative_125_12)).trans (by with_unfolding_all rfl)

theorem derivative_1524_12 : e1524.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1516_12) (congrArg (Expr.smartMul e1516) derivative_101_12)).trans (by with_unfolding_all rfl)

theorem derivative_1525_12 : e1525.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1512_12) (congrArg (Expr.smartMul e1512) derivative_86_12)).trans (by with_unfolding_all rfl)

theorem derivative_1526_12 : e1526.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1525_12).trans (by with_unfolding_all rfl)

theorem derivative_1527_12 : e1527.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1524_12 derivative_1526_12).trans (by with_unfolding_all rfl)

theorem derivative_1528_12 : e1528.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1527_12) (congrArg (Expr.smartMul e1527) derivative_111_12)).trans (by with_unfolding_all rfl)

theorem derivative_1529_12 : e1529.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1512_12) (congrArg (Expr.smartMul e1512) derivative_101_12)).trans (by with_unfolding_all rfl)

theorem derivative_1530_12 : e1530.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1516_12) (congrArg (Expr.smartMul e1516) derivative_86_12)).trans (by with_unfolding_all rfl)

theorem derivative_1531_12 : e1531.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1529_12 derivative_1530_12).trans (by with_unfolding_all rfl)

theorem derivative_1532_12 : e1532.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1531_12) (congrArg (Expr.smartMul e1531) derivative_104_12)).trans (by with_unfolding_all rfl)

theorem derivative_1533_12 : e1533.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1532_12 derivative_1532_12).trans (by with_unfolding_all rfl)

theorem derivative_1534_12 : e1534.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1533_12).trans (by with_unfolding_all rfl)

theorem derivative_1535_12 : e1535.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e307) derivative_1534_12) (congrArg (Expr.smartMul e1534) derivative_307_12)).trans (by with_unfolding_all rfl)

theorem derivative_1536_12 : e1536.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1535_12) (congrArg (Expr.smartMul e1535) derivative_101_12)).trans (by with_unfolding_all rfl)

theorem derivative_1537_12 : e1537.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1531_12) (congrArg (Expr.smartMul e1531) derivative_86_12)).trans (by with_unfolding_all rfl)

theorem derivative_1538_12 : e1538.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1536_12 derivative_1537_12).trans (by with_unfolding_all rfl)

theorem derivative_1539_12 : e1539.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1538_12) (congrArg (Expr.smartMul e1538) derivative_115_12)).trans (by with_unfolding_all rfl)

theorem derivative_1540_12 : e1540.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1528_12 derivative_1539_12).trans (by with_unfolding_all rfl)

theorem derivative_1541_12 : e1541.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e296) derivative_1540_12) (congrArg (Expr.smartMul e1540) derivative_296_12)).trans (by with_unfolding_all rfl)

theorem derivative_1542_12 : e1542.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1541_12) (congrArg (Expr.smartMul e1541) derivative_122_12)).trans (by with_unfolding_all rfl)

theorem derivative_1543_12 : e1543.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1535_12) (congrArg (Expr.smartMul e1535) derivative_97_12)).trans (by with_unfolding_all rfl)

theorem derivative_1544_12 : e1544.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1516_12) (congrArg (Expr.smartMul e1516) derivative_108_12)).trans (by with_unfolding_all rfl)

theorem derivative_1545_12 : e1545.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1543_12 derivative_1544_12).trans (by with_unfolding_all rfl)

theorem derivative_1546_12 : e1546.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1545_12) (congrArg (Expr.smartMul e1545) derivative_124_12)).trans (by with_unfolding_all rfl)

theorem derivative_1547_12 : e1547.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1542_12 derivative_1546_12).trans (by with_unfolding_all rfl)

theorem derivative_1548_12 : e1548.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1547_12) (congrArg (Expr.smartMul e1547) derivative_129_12)).trans (by with_unfolding_all rfl)

theorem derivative_1549_12 : e1549.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1523_12 derivative_1548_12).trans (by with_unfolding_all rfl)

theorem derivative_1550_12 : e1550.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e331) derivative_1538_12) (congrArg (Expr.smartMul e1538) derivative_331_12)).trans (by with_unfolding_all rfl)

theorem derivative_1551_12 : e1551.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1550_12) (congrArg (Expr.smartMul e1550) derivative_119_12)).trans (by with_unfolding_all rfl)

theorem derivative_1552_12 : e1552.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1531_12) (congrArg (Expr.smartMul e1531) derivative_101_12)).trans (by with_unfolding_all rfl)

theorem derivative_1553_12 : e1553.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1535_12) (congrArg (Expr.smartMul e1535) derivative_86_12)).trans (by with_unfolding_all rfl)

theorem derivative_1554_12 : e1554.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1553_12).trans (by with_unfolding_all rfl)

theorem derivative_1555_12 : e1555.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1552_12 derivative_1554_12).trans (by with_unfolding_all rfl)

theorem derivative_1556_12 : e1556.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1555_12) (congrArg (Expr.smartMul e1555) derivative_120_12)).trans (by with_unfolding_all rfl)

theorem derivative_1557_12 : e1557.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1551_12 derivative_1556_12).trans (by with_unfolding_all rfl)

theorem derivative_1558_12 : e1558.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1557_12) (congrArg (Expr.smartMul e1557) derivative_73_12)).trans (by with_unfolding_all rfl)

theorem derivative_1559_12 : e1559.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1549_12 derivative_1558_12).trans (by with_unfolding_all rfl)

theorem derivative_1560_12 : e1560.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1557_12) (congrArg (Expr.smartMul e1557) derivative_121_12)).trans (by with_unfolding_all rfl)

theorem derivative_1561_12 : e1561.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1560_12 derivative_1560_12).trans (by with_unfolding_all rfl)

theorem derivative_1562_12 : e1562.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e351) derivative_1561_12) (congrArg (Expr.smartMul e1561) derivative_351_12)).trans (by with_unfolding_all rfl)

theorem derivative_1563_12 : e1563.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e349) derivative_1562_12) (congrArg (Expr.smartMul e1562) derivative_349_12)).trans (by with_unfolding_all rfl)

theorem derivative_1564_12 : e1564.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1563_12) (congrArg (Expr.smartMul e1563) derivative_121_12)).trans (by with_unfolding_all rfl)

theorem derivative_1565_12 : e1565.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1557_12) (congrArg (Expr.smartMul e1557) derivative_147_12)).trans (by with_unfolding_all rfl)

theorem derivative_1566_12 : e1566.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1564_12 derivative_1565_12).trans (by with_unfolding_all rfl)

theorem derivative_1567_12 : e1567.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1566_12) (congrArg (Expr.smartMul e1566) derivative_148_12)).trans (by with_unfolding_all rfl)

theorem derivative_1568_12 : e1568.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1567_12 derivative_1567_12).trans (by with_unfolding_all rfl)

theorem derivative_1569_12 : e1569.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1568_12).trans (by with_unfolding_all rfl)

theorem derivative_1570_12 : e1570.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e346) derivative_1569_12) (congrArg (Expr.smartMul e1569) derivative_346_12)).trans (by with_unfolding_all rfl)

theorem derivative_1571_12 : e1571.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e344) derivative_1570_12) (congrArg (Expr.smartMul e1570) derivative_344_12)).trans (by with_unfolding_all rfl)

theorem derivative_1572_12 : e1572.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1571_12) (congrArg (Expr.smartMul e1571) derivative_183_12)).trans (by with_unfolding_all rfl)

theorem derivative_1573_12 : e1573.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1566_12) (congrArg (Expr.smartMul e1566) derivative_67_12)).trans (by with_unfolding_all rfl)

theorem derivative_1574_12 : e1574.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1573_12) (congrArg (Expr.smartMul e1573) derivative_184_12)).trans (by with_unfolding_all rfl)

theorem derivative_1575_12 : e1575.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1572_12 derivative_1574_12).trans (by with_unfolding_all rfl)

theorem derivative_1576_12 : e1576.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1559_12 derivative_1575_12).trans (by with_unfolding_all rfl)

theorem derivative_1577_12 : e1577.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1576_12) (congrArg (Expr.smartMul e1576) derivative_182_12)).trans (by with_unfolding_all rfl)

theorem derivative_1578_12 : e1578.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1570_12) (congrArg (Expr.smartMul e1570) derivative_158_12)).trans (by with_unfolding_all rfl)

theorem derivative_1579_12 : e1579.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1566_12) (congrArg (Expr.smartMul e1566) derivative_143_12)).trans (by with_unfolding_all rfl)

theorem derivative_1580_12 : e1580.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1579_12).trans (by with_unfolding_all rfl)

theorem derivative_1581_12 : e1581.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1578_12 derivative_1580_12).trans (by with_unfolding_all rfl)

theorem derivative_1582_12 : e1582.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1581_12) (congrArg (Expr.smartMul e1581) derivative_168_12)).trans (by with_unfolding_all rfl)

theorem derivative_1583_12 : e1583.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1566_12) (congrArg (Expr.smartMul e1566) derivative_158_12)).trans (by with_unfolding_all rfl)

theorem derivative_1584_12 : e1584.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1570_12) (congrArg (Expr.smartMul e1570) derivative_143_12)).trans (by with_unfolding_all rfl)

theorem derivative_1585_12 : e1585.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1583_12 derivative_1584_12).trans (by with_unfolding_all rfl)

theorem derivative_1586_12 : e1586.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1585_12) (congrArg (Expr.smartMul e1585) derivative_161_12)).trans (by with_unfolding_all rfl)

theorem derivative_1587_12 : e1587.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1586_12 derivative_1586_12).trans (by with_unfolding_all rfl)

theorem derivative_1588_12 : e1588.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1587_12).trans (by with_unfolding_all rfl)

theorem derivative_1589_12 : e1589.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e383) derivative_1588_12) (congrArg (Expr.smartMul e1588) derivative_383_12)).trans (by with_unfolding_all rfl)

theorem derivative_1590_12 : e1590.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1589_12) (congrArg (Expr.smartMul e1589) derivative_158_12)).trans (by with_unfolding_all rfl)

theorem derivative_1591_12 : e1591.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1585_12) (congrArg (Expr.smartMul e1585) derivative_143_12)).trans (by with_unfolding_all rfl)

theorem derivative_1592_12 : e1592.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1590_12 derivative_1591_12).trans (by with_unfolding_all rfl)

theorem derivative_1593_12 : e1593.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1592_12) (congrArg (Expr.smartMul e1592) derivative_172_12)).trans (by with_unfolding_all rfl)

theorem derivative_1594_12 : e1594.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1582_12 derivative_1593_12).trans (by with_unfolding_all rfl)

theorem derivative_1595_12 : e1595.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e372) derivative_1594_12) (congrArg (Expr.smartMul e1594) derivative_372_12)).trans (by with_unfolding_all rfl)

theorem derivative_1596_12 : e1596.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1595_12) (congrArg (Expr.smartMul e1595) derivative_179_12)).trans (by with_unfolding_all rfl)

theorem derivative_1597_12 : e1597.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1589_12) (congrArg (Expr.smartMul e1589) derivative_154_12)).trans (by with_unfolding_all rfl)

theorem derivative_1598_12 : e1598.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1570_12) (congrArg (Expr.smartMul e1570) derivative_165_12)).trans (by with_unfolding_all rfl)

theorem derivative_1599_12 : e1599.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1597_12 derivative_1598_12).trans (by with_unfolding_all rfl)

theorem derivative_1600_12 : e1600.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1599_12) (congrArg (Expr.smartMul e1599) derivative_181_12)).trans (by with_unfolding_all rfl)

theorem derivative_1601_12 : e1601.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1596_12 derivative_1600_12).trans (by with_unfolding_all rfl)

theorem derivative_1602_12 : e1602.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1601_12) (congrArg (Expr.smartMul e1601) derivative_186_12)).trans (by with_unfolding_all rfl)

theorem derivative_1603_12 : e1603.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1577_12 derivative_1602_12).trans (by with_unfolding_all rfl)

theorem derivative_1604_12 : e1604.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e407) derivative_1592_12) (congrArg (Expr.smartMul e1592) derivative_407_12)).trans (by with_unfolding_all rfl)

theorem derivative_1605_12 : e1605.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1604_12) (congrArg (Expr.smartMul e1604) derivative_176_12)).trans (by with_unfolding_all rfl)

theorem derivative_1606_12 : e1606.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1585_12) (congrArg (Expr.smartMul e1585) derivative_158_12)).trans (by with_unfolding_all rfl)

theorem derivative_1607_12 : e1607.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1589_12) (congrArg (Expr.smartMul e1589) derivative_143_12)).trans (by with_unfolding_all rfl)

theorem derivative_1608_12 : e1608.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1607_12).trans (by with_unfolding_all rfl)

theorem derivative_1609_12 : e1609.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1606_12 derivative_1608_12).trans (by with_unfolding_all rfl)

theorem derivative_1610_12 : e1610.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1609_12) (congrArg (Expr.smartMul e1609) derivative_177_12)).trans (by with_unfolding_all rfl)

theorem derivative_1611_12 : e1611.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1605_12 derivative_1610_12).trans (by with_unfolding_all rfl)

theorem derivative_1612_12 : e1612.diff ⟨12, by decide⟩ = e1611 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1611_12) (congrArg (Expr.smartMul e1611) derivative_188_12)).trans (by with_unfolding_all rfl)

theorem derivative_1613_12 : e1613.diff ⟨12, by decide⟩ = e1611 := (congrArg₂ Expr.smartAdd derivative_1603_12 derivative_1612_12).trans (by with_unfolding_all rfl)

theorem derivative_195_13 : e195.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_5_13).trans (by with_unfolding_all rfl)

theorem derivative_1445_13 : e1445.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e195) derivative_2_13) (congrArg (Expr.smartMul e2) derivative_195_13)).trans (by with_unfolding_all rfl)

theorem derivative_192_13 : e192.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_13) (congrArg (Expr.smartMul e6) derivative_6_13)).trans (by with_unfolding_all rfl)

theorem derivative_193_13 : e193.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e192 e192)))) derivative_192_13).trans (by with_unfolding_all rfl)

theorem derivative_194_13 : e194.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_193_13).trans (by with_unfolding_all rfl)

theorem derivative_1446_13 : e1446.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_1445_13) (congrArg (Expr.smartMul e1445) derivative_194_13)).trans (by with_unfolding_all rfl)

theorem derivative_1447_13 : e1447.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1446_13) (congrArg (Expr.smartMul e1446) derivative_5_13)).trans (by with_unfolding_all rfl)

theorem derivative_1448_13 : e1448.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_13) (congrArg (Expr.smartMul e2) derivative_6_13)).trans (by with_unfolding_all rfl)

theorem derivative_1449_13 : e1449.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1448_13) (congrArg (Expr.smartMul e1448) derivative_7_13)).trans (by with_unfolding_all rfl)

theorem derivative_1450_13 : e1450.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1447_13 derivative_1449_13).trans (by with_unfolding_all rfl)

theorem derivative_1451_13 : e1451.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1450_13) (congrArg (Expr.smartMul e1450) derivative_10_13)).trans (by with_unfolding_all rfl)

theorem derivative_1452_13 : e1452.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1450_13) (congrArg (Expr.smartMul e1450) derivative_8_13)).trans (by with_unfolding_all rfl)

theorem derivative_1453_13 : e1453.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1452_13 derivative_1452_13).trans (by with_unfolding_all rfl)

theorem derivative_204_13 : e204.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_13) (congrArg (Expr.smartMul e30) derivative_13_13)).trans (by with_unfolding_all rfl)

theorem derivative_205_13 : e205.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e204 e204)))) derivative_204_13).trans (by with_unfolding_all rfl)

theorem derivative_1454_13 : e1454.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e205) derivative_1453_13) (congrArg (Expr.smartMul e1453) derivative_205_13)).trans (by with_unfolding_all rfl)

theorem derivative_201_13 : e201.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_13) (congrArg (Expr.smartMul e30) derivative_30_13)).trans (by with_unfolding_all rfl)

theorem derivative_202_13 : e202.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e201 e201)))) derivative_201_13).trans (by with_unfolding_all rfl)

theorem derivative_203_13 : e203.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_202_13).trans (by with_unfolding_all rfl)

theorem derivative_1455_13 : e1455.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e203) derivative_1454_13) (congrArg (Expr.smartMul e1454) derivative_203_13)).trans (by with_unfolding_all rfl)

theorem derivative_1456_13 : e1456.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1455_13) (congrArg (Expr.smartMul e1455) derivative_8_13)).trans (by with_unfolding_all rfl)

theorem derivative_1457_13 : e1457.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1450_13) (congrArg (Expr.smartMul e1450) derivative_31_13)).trans (by with_unfolding_all rfl)

theorem derivative_1458_13 : e1458.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1456_13 derivative_1457_13).trans (by with_unfolding_all rfl)

theorem derivative_1459_13 : e1459.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1458_13) (congrArg (Expr.smartMul e1458) derivative_32_13)).trans (by with_unfolding_all rfl)

theorem derivative_1460_13 : e1460.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1459_13 derivative_1459_13).trans (by with_unfolding_all rfl)

theorem derivative_1461_13 : e1461.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1460_13).trans (by with_unfolding_all rfl)

theorem derivative_1462_13 : e1462.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e200) derivative_1461_13) (congrArg (Expr.smartMul e1461) derivative_200_13)).trans (by with_unfolding_all rfl)

theorem derivative_1463_13 : e1463.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e198) derivative_1462_13) (congrArg (Expr.smartMul e1462) derivative_198_13)).trans (by with_unfolding_all rfl)

theorem derivative_1464_13 : e1464.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1463_13) (congrArg (Expr.smartMul e1463) derivative_68_13)).trans (by with_unfolding_all rfl)

theorem derivative_1465_13 : e1465.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1458_13) (congrArg (Expr.smartMul e1458) derivative_67_13)).trans (by with_unfolding_all rfl)

theorem derivative_1466_13 : e1466.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1465_13) (congrArg (Expr.smartMul e1465) derivative_69_13)).trans (by with_unfolding_all rfl)

theorem derivative_1467_13 : e1467.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1464_13 derivative_1466_13).trans (by with_unfolding_all rfl)

theorem derivative_1468_13 : e1468.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1451_13 derivative_1467_13).trans (by with_unfolding_all rfl)

theorem derivative_1469_13 : e1469.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1468_13) (congrArg (Expr.smartMul e1468) derivative_66_13)).trans (by with_unfolding_all rfl)

theorem derivative_1470_13 : e1470.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1462_13) (congrArg (Expr.smartMul e1462) derivative_42_13)).trans (by with_unfolding_all rfl)

theorem derivative_1471_13 : e1471.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1458_13) (congrArg (Expr.smartMul e1458) derivative_26_13)).trans (by with_unfolding_all rfl)

theorem derivative_1472_13 : e1472.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1471_13).trans (by with_unfolding_all rfl)

theorem derivative_1473_13 : e1473.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1470_13 derivative_1472_13).trans (by with_unfolding_all rfl)

theorem derivative_1474_13 : e1474.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1473_13) (congrArg (Expr.smartMul e1473) derivative_52_13)).trans (by with_unfolding_all rfl)

theorem derivative_1475_13 : e1475.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1458_13) (congrArg (Expr.smartMul e1458) derivative_42_13)).trans (by with_unfolding_all rfl)

theorem derivative_1476_13 : e1476.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1462_13) (congrArg (Expr.smartMul e1462) derivative_26_13)).trans (by with_unfolding_all rfl)

theorem derivative_1477_13 : e1477.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1475_13 derivative_1476_13).trans (by with_unfolding_all rfl)

theorem derivative_1478_13 : e1478.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1477_13) (congrArg (Expr.smartMul e1477) derivative_45_13)).trans (by with_unfolding_all rfl)

theorem derivative_1479_13 : e1479.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1478_13 derivative_1478_13).trans (by with_unfolding_all rfl)

theorem derivative_1480_13 : e1480.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1479_13).trans (by with_unfolding_all rfl)

theorem derivative_1481_13 : e1481.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1480_13) (congrArg (Expr.smartMul e1480) derivative_227_13)).trans (by with_unfolding_all rfl)

theorem derivative_1482_13 : e1482.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1481_13) (congrArg (Expr.smartMul e1481) derivative_42_13)).trans (by with_unfolding_all rfl)

theorem derivative_1483_13 : e1483.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1477_13) (congrArg (Expr.smartMul e1477) derivative_26_13)).trans (by with_unfolding_all rfl)

theorem derivative_1484_13 : e1484.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1482_13 derivative_1483_13).trans (by with_unfolding_all rfl)

theorem derivative_1485_13 : e1485.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1484_13) (congrArg (Expr.smartMul e1484) derivative_56_13)).trans (by with_unfolding_all rfl)

theorem derivative_1486_13 : e1486.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1474_13 derivative_1485_13).trans (by with_unfolding_all rfl)

theorem derivative_1487_13 : e1487.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e208) derivative_1486_13) (congrArg (Expr.smartMul e1486) derivative_208_13)).trans (by with_unfolding_all rfl)

theorem derivative_1488_13 : e1488.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1487_13) (congrArg (Expr.smartMul e1487) derivative_63_13)).trans (by with_unfolding_all rfl)

theorem derivative_1489_13 : e1489.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1481_13) (congrArg (Expr.smartMul e1481) derivative_38_13)).trans (by with_unfolding_all rfl)

theorem derivative_1490_13 : e1490.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1462_13) (congrArg (Expr.smartMul e1462) derivative_49_13)).trans (by with_unfolding_all rfl)

theorem derivative_1491_13 : e1491.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1489_13 derivative_1490_13).trans (by with_unfolding_all rfl)

theorem derivative_1492_13 : e1492.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1491_13) (congrArg (Expr.smartMul e1491) derivative_65_13)).trans (by with_unfolding_all rfl)

theorem derivative_1493_13 : e1493.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1488_13 derivative_1492_13).trans (by with_unfolding_all rfl)

theorem derivative_1494_13 : e1494.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1493_13) (congrArg (Expr.smartMul e1493) derivative_71_13)).trans (by with_unfolding_all rfl)

theorem derivative_1495_13 : e1495.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1469_13 derivative_1494_13).trans (by with_unfolding_all rfl)

theorem derivative_1496_13 : e1496.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1484_13) (congrArg (Expr.smartMul e1484) derivative_251_13)).trans (by with_unfolding_all rfl)

theorem derivative_1497_13 : e1497.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1496_13) (congrArg (Expr.smartMul e1496) derivative_60_13)).trans (by with_unfolding_all rfl)

theorem derivative_1498_13 : e1498.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1477_13) (congrArg (Expr.smartMul e1477) derivative_42_13)).trans (by with_unfolding_all rfl)

theorem derivative_1499_13 : e1499.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1481_13) (congrArg (Expr.smartMul e1481) derivative_26_13)).trans (by with_unfolding_all rfl)

theorem derivative_1500_13 : e1500.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1499_13).trans (by with_unfolding_all rfl)

theorem derivative_1501_13 : e1501.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1498_13 derivative_1500_13).trans (by with_unfolding_all rfl)

theorem derivative_1502_13 : e1502.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1501_13) (congrArg (Expr.smartMul e1501) derivative_61_13)).trans (by with_unfolding_all rfl)

theorem derivative_1503_13 : e1503.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1497_13 derivative_1502_13).trans (by with_unfolding_all rfl)

theorem derivative_1504_13 : e1504.diff ⟨13, by decide⟩ = e1503 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1503_13) (congrArg (Expr.smartMul e1503) derivative_73_13)).trans (by with_unfolding_all rfl)

theorem derivative_1505_13 : e1505.diff ⟨13, by decide⟩ = e1503 := (congrArg₂ Expr.smartAdd derivative_1495_13 derivative_1504_13).trans (by with_unfolding_all rfl)

theorem derivative_1506_13 : e1506.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1503_13) (congrArg (Expr.smartMul e1503) derivative_62_13)).trans (by with_unfolding_all rfl)

theorem derivative_1507_13 : e1507.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1506_13 derivative_1506_13).trans (by with_unfolding_all rfl)

theorem derivative_1508_13 : e1508.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e275) derivative_1507_13) (congrArg (Expr.smartMul e1507) derivative_275_13)).trans (by with_unfolding_all rfl)

theorem derivative_1509_13 : e1509.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e273) derivative_1508_13) (congrArg (Expr.smartMul e1508) derivative_273_13)).trans (by with_unfolding_all rfl)

theorem derivative_1510_13 : e1510.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1509_13) (congrArg (Expr.smartMul e1509) derivative_62_13)).trans (by with_unfolding_all rfl)

theorem derivative_1511_13 : e1511.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1503_13) (congrArg (Expr.smartMul e1503) derivative_90_13)).trans (by with_unfolding_all rfl)

theorem derivative_1512_13 : e1512.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1510_13 derivative_1511_13).trans (by with_unfolding_all rfl)

theorem derivative_1513_13 : e1513.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1512_13) (congrArg (Expr.smartMul e1512) derivative_91_13)).trans (by with_unfolding_all rfl)

theorem derivative_1514_13 : e1514.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1513_13 derivative_1513_13).trans (by with_unfolding_all rfl)

theorem derivative_1515_13 : e1515.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1514_13).trans (by with_unfolding_all rfl)

theorem derivative_1516_13 : e1516.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e270) derivative_1515_13) (congrArg (Expr.smartMul e1515) derivative_270_13)).trans (by with_unfolding_all rfl)

theorem derivative_1517_13 : e1517.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e268) derivative_1516_13) (congrArg (Expr.smartMul e1516) derivative_268_13)).trans (by with_unfolding_all rfl)

theorem derivative_1518_13 : e1518.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1517_13) (congrArg (Expr.smartMul e1517) derivative_126_13)).trans (by with_unfolding_all rfl)

theorem derivative_1519_13 : e1519.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1512_13) (congrArg (Expr.smartMul e1512) derivative_67_13)).trans (by with_unfolding_all rfl)

theorem derivative_1520_13 : e1520.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1519_13) (congrArg (Expr.smartMul e1519) derivative_127_13)).trans (by with_unfolding_all rfl)

theorem derivative_1521_13 : e1521.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1518_13 derivative_1520_13).trans (by with_unfolding_all rfl)

theorem derivative_1522_13 : e1522.diff ⟨13, by decide⟩ = e1503 := (congrArg₂ Expr.smartAdd derivative_1505_13 derivative_1521_13).trans (by with_unfolding_all rfl)

theorem derivative_1523_13 : e1523.diff ⟨13, by decide⟩ = e22398 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1522_13) (congrArg (Expr.smartMul e1522) derivative_125_13)).trans (by with_unfolding_all rfl)

theorem derivative_1524_13 : e1524.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1516_13) (congrArg (Expr.smartMul e1516) derivative_101_13)).trans (by with_unfolding_all rfl)

theorem derivative_1525_13 : e1525.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1512_13) (congrArg (Expr.smartMul e1512) derivative_86_13)).trans (by with_unfolding_all rfl)

theorem derivative_1526_13 : e1526.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1525_13).trans (by with_unfolding_all rfl)

theorem derivative_1527_13 : e1527.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1524_13 derivative_1526_13).trans (by with_unfolding_all rfl)

theorem derivative_1528_13 : e1528.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1527_13) (congrArg (Expr.smartMul e1527) derivative_111_13)).trans (by with_unfolding_all rfl)

theorem derivative_1529_13 : e1529.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1512_13) (congrArg (Expr.smartMul e1512) derivative_101_13)).trans (by with_unfolding_all rfl)

theorem derivative_1530_13 : e1530.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1516_13) (congrArg (Expr.smartMul e1516) derivative_86_13)).trans (by with_unfolding_all rfl)

theorem derivative_1531_13 : e1531.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1529_13 derivative_1530_13).trans (by with_unfolding_all rfl)

theorem derivative_1532_13 : e1532.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1531_13) (congrArg (Expr.smartMul e1531) derivative_104_13)).trans (by with_unfolding_all rfl)

theorem derivative_1533_13 : e1533.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1532_13 derivative_1532_13).trans (by with_unfolding_all rfl)

theorem derivative_1534_13 : e1534.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1533_13).trans (by with_unfolding_all rfl)

theorem derivative_1535_13 : e1535.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e307) derivative_1534_13) (congrArg (Expr.smartMul e1534) derivative_307_13)).trans (by with_unfolding_all rfl)

theorem derivative_1536_13 : e1536.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1535_13) (congrArg (Expr.smartMul e1535) derivative_101_13)).trans (by with_unfolding_all rfl)

theorem derivative_1537_13 : e1537.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1531_13) (congrArg (Expr.smartMul e1531) derivative_86_13)).trans (by with_unfolding_all rfl)

theorem derivative_1538_13 : e1538.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1536_13 derivative_1537_13).trans (by with_unfolding_all rfl)

theorem derivative_1539_13 : e1539.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1538_13) (congrArg (Expr.smartMul e1538) derivative_115_13)).trans (by with_unfolding_all rfl)

theorem derivative_1540_13 : e1540.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1528_13 derivative_1539_13).trans (by with_unfolding_all rfl)

theorem derivative_1541_13 : e1541.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e296) derivative_1540_13) (congrArg (Expr.smartMul e1540) derivative_296_13)).trans (by with_unfolding_all rfl)

theorem derivative_1542_13 : e1542.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1541_13) (congrArg (Expr.smartMul e1541) derivative_122_13)).trans (by with_unfolding_all rfl)

theorem derivative_1543_13 : e1543.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1535_13) (congrArg (Expr.smartMul e1535) derivative_97_13)).trans (by with_unfolding_all rfl)

theorem derivative_1544_13 : e1544.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1516_13) (congrArg (Expr.smartMul e1516) derivative_108_13)).trans (by with_unfolding_all rfl)

theorem derivative_1545_13 : e1545.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1543_13 derivative_1544_13).trans (by with_unfolding_all rfl)

theorem derivative_1546_13 : e1546.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1545_13) (congrArg (Expr.smartMul e1545) derivative_124_13)).trans (by with_unfolding_all rfl)

theorem derivative_1547_13 : e1547.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1542_13 derivative_1546_13).trans (by with_unfolding_all rfl)

theorem derivative_1548_13 : e1548.diff ⟨13, by decide⟩ = e24424 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1547_13) (congrArg (Expr.smartMul e1547) derivative_129_13)).trans (by with_unfolding_all rfl)

theorem derivative_1549_13 : e1549.diff ⟨13, by decide⟩ = e24425 := (congrArg₂ Expr.smartAdd derivative_1523_13 derivative_1548_13).trans (by with_unfolding_all rfl)

theorem derivative_1550_13 : e1550.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e331) derivative_1538_13) (congrArg (Expr.smartMul e1538) derivative_331_13)).trans (by with_unfolding_all rfl)

theorem derivative_1551_13 : e1551.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1550_13) (congrArg (Expr.smartMul e1550) derivative_119_13)).trans (by with_unfolding_all rfl)

theorem derivative_1552_13 : e1552.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1531_13) (congrArg (Expr.smartMul e1531) derivative_101_13)).trans (by with_unfolding_all rfl)

theorem derivative_1553_13 : e1553.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1535_13) (congrArg (Expr.smartMul e1535) derivative_86_13)).trans (by with_unfolding_all rfl)

theorem derivative_1554_13 : e1554.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1553_13).trans (by with_unfolding_all rfl)

theorem derivative_1555_13 : e1555.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1552_13 derivative_1554_13).trans (by with_unfolding_all rfl)

theorem derivative_1556_13 : e1556.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1555_13) (congrArg (Expr.smartMul e1555) derivative_120_13)).trans (by with_unfolding_all rfl)

theorem derivative_1557_13 : e1557.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1551_13 derivative_1556_13).trans (by with_unfolding_all rfl)

theorem derivative_1558_13 : e1558.diff ⟨13, by decide⟩ = e1557 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1557_13) (congrArg (Expr.smartMul e1557) derivative_73_13)).trans (by with_unfolding_all rfl)

theorem derivative_1559_13 : e1559.diff ⟨13, by decide⟩ = e24426 := (congrArg₂ Expr.smartAdd derivative_1549_13 derivative_1558_13).trans (by with_unfolding_all rfl)

theorem derivative_1560_13 : e1560.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1557_13) (congrArg (Expr.smartMul e1557) derivative_121_13)).trans (by with_unfolding_all rfl)

theorem derivative_1561_13 : e1561.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1560_13 derivative_1560_13).trans (by with_unfolding_all rfl)

theorem derivative_1562_13 : e1562.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e351) derivative_1561_13) (congrArg (Expr.smartMul e1561) derivative_351_13)).trans (by with_unfolding_all rfl)

theorem derivative_1563_13 : e1563.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e349) derivative_1562_13) (congrArg (Expr.smartMul e1562) derivative_349_13)).trans (by with_unfolding_all rfl)

theorem derivative_1564_13 : e1564.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1563_13) (congrArg (Expr.smartMul e1563) derivative_121_13)).trans (by with_unfolding_all rfl)

theorem derivative_1565_13 : e1565.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1557_13) (congrArg (Expr.smartMul e1557) derivative_147_13)).trans (by with_unfolding_all rfl)

theorem derivative_1566_13 : e1566.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1564_13 derivative_1565_13).trans (by with_unfolding_all rfl)

theorem derivative_1567_13 : e1567.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1566_13) (congrArg (Expr.smartMul e1566) derivative_148_13)).trans (by with_unfolding_all rfl)

theorem derivative_1568_13 : e1568.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1567_13 derivative_1567_13).trans (by with_unfolding_all rfl)

theorem derivative_1569_13 : e1569.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1568_13).trans (by with_unfolding_all rfl)

theorem derivative_1570_13 : e1570.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e346) derivative_1569_13) (congrArg (Expr.smartMul e1569) derivative_346_13)).trans (by with_unfolding_all rfl)

theorem derivative_1571_13 : e1571.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e344) derivative_1570_13) (congrArg (Expr.smartMul e1570) derivative_344_13)).trans (by with_unfolding_all rfl)

theorem derivative_1572_13 : e1572.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1571_13) (congrArg (Expr.smartMul e1571) derivative_183_13)).trans (by with_unfolding_all rfl)

theorem derivative_1573_13 : e1573.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1566_13) (congrArg (Expr.smartMul e1566) derivative_67_13)).trans (by with_unfolding_all rfl)

theorem derivative_1574_13 : e1574.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1573_13) (congrArg (Expr.smartMul e1573) derivative_184_13)).trans (by with_unfolding_all rfl)

theorem derivative_1575_13 : e1575.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1572_13 derivative_1574_13).trans (by with_unfolding_all rfl)

theorem derivative_1576_13 : e1576.diff ⟨13, by decide⟩ = e24426 := (congrArg₂ Expr.smartAdd derivative_1559_13 derivative_1575_13).trans (by with_unfolding_all rfl)

theorem derivative_1577_13 : e1577.diff ⟨13, by decide⟩ = e24427 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1576_13) (congrArg (Expr.smartMul e1576) derivative_182_13)).trans (by with_unfolding_all rfl)

theorem derivative_1578_13 : e1578.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1570_13) (congrArg (Expr.smartMul e1570) derivative_158_13)).trans (by with_unfolding_all rfl)

theorem derivative_1579_13 : e1579.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1566_13) (congrArg (Expr.smartMul e1566) derivative_143_13)).trans (by with_unfolding_all rfl)

theorem derivative_1580_13 : e1580.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1579_13).trans (by with_unfolding_all rfl)

theorem derivative_1581_13 : e1581.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1578_13 derivative_1580_13).trans (by with_unfolding_all rfl)

theorem derivative_1582_13 : e1582.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1581_13) (congrArg (Expr.smartMul e1581) derivative_168_13)).trans (by with_unfolding_all rfl)

theorem derivative_1583_13 : e1583.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1566_13) (congrArg (Expr.smartMul e1566) derivative_158_13)).trans (by with_unfolding_all rfl)

theorem derivative_1584_13 : e1584.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1570_13) (congrArg (Expr.smartMul e1570) derivative_143_13)).trans (by with_unfolding_all rfl)

theorem derivative_1585_13 : e1585.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1583_13 derivative_1584_13).trans (by with_unfolding_all rfl)

theorem derivative_1586_13 : e1586.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1585_13) (congrArg (Expr.smartMul e1585) derivative_161_13)).trans (by with_unfolding_all rfl)

theorem derivative_1587_13 : e1587.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1586_13 derivative_1586_13).trans (by with_unfolding_all rfl)

theorem derivative_1588_13 : e1588.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1587_13).trans (by with_unfolding_all rfl)

theorem derivative_1589_13 : e1589.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e383) derivative_1588_13) (congrArg (Expr.smartMul e1588) derivative_383_13)).trans (by with_unfolding_all rfl)

theorem derivative_1590_13 : e1590.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1589_13) (congrArg (Expr.smartMul e1589) derivative_158_13)).trans (by with_unfolding_all rfl)

theorem derivative_1591_13 : e1591.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1585_13) (congrArg (Expr.smartMul e1585) derivative_143_13)).trans (by with_unfolding_all rfl)

theorem derivative_1592_13 : e1592.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1590_13 derivative_1591_13).trans (by with_unfolding_all rfl)

theorem derivative_1593_13 : e1593.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1592_13) (congrArg (Expr.smartMul e1592) derivative_172_13)).trans (by with_unfolding_all rfl)

theorem derivative_1594_13 : e1594.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1582_13 derivative_1593_13).trans (by with_unfolding_all rfl)

theorem derivative_1595_13 : e1595.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e372) derivative_1594_13) (congrArg (Expr.smartMul e1594) derivative_372_13)).trans (by with_unfolding_all rfl)

theorem derivative_1596_13 : e1596.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1595_13) (congrArg (Expr.smartMul e1595) derivative_179_13)).trans (by with_unfolding_all rfl)

theorem derivative_1597_13 : e1597.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1589_13) (congrArg (Expr.smartMul e1589) derivative_154_13)).trans (by with_unfolding_all rfl)

theorem derivative_1598_13 : e1598.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1570_13) (congrArg (Expr.smartMul e1570) derivative_165_13)).trans (by with_unfolding_all rfl)

theorem derivative_1599_13 : e1599.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1597_13 derivative_1598_13).trans (by with_unfolding_all rfl)

theorem derivative_1600_13 : e1600.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1599_13) (congrArg (Expr.smartMul e1599) derivative_181_13)).trans (by with_unfolding_all rfl)

theorem derivative_1601_13 : e1601.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1596_13 derivative_1600_13).trans (by with_unfolding_all rfl)

theorem derivative_1602_13 : e1602.diff ⟨13, by decide⟩ = e24428 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1601_13) (congrArg (Expr.smartMul e1601) derivative_186_13)).trans (by with_unfolding_all rfl)

theorem derivative_1603_13 : e1603.diff ⟨13, by decide⟩ = e24429 := (congrArg₂ Expr.smartAdd derivative_1577_13 derivative_1602_13).trans (by with_unfolding_all rfl)

theorem derivative_1604_13 : e1604.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e407) derivative_1592_13) (congrArg (Expr.smartMul e1592) derivative_407_13)).trans (by with_unfolding_all rfl)

theorem derivative_1605_13 : e1605.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1604_13) (congrArg (Expr.smartMul e1604) derivative_176_13)).trans (by with_unfolding_all rfl)

theorem derivative_1606_13 : e1606.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1585_13) (congrArg (Expr.smartMul e1585) derivative_158_13)).trans (by with_unfolding_all rfl)

theorem derivative_1607_13 : e1607.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1589_13) (congrArg (Expr.smartMul e1589) derivative_143_13)).trans (by with_unfolding_all rfl)

theorem derivative_1608_13 : e1608.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1607_13).trans (by with_unfolding_all rfl)

theorem derivative_1609_13 : e1609.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1606_13 derivative_1608_13).trans (by with_unfolding_all rfl)

theorem derivative_1610_13 : e1610.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1609_13) (congrArg (Expr.smartMul e1609) derivative_177_13)).trans (by with_unfolding_all rfl)

theorem derivative_1611_13 : e1611.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1605_13 derivative_1610_13).trans (by with_unfolding_all rfl)

theorem derivative_1612_13 : e1612.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1611_13) (congrArg (Expr.smartMul e1611) derivative_188_13)).trans (by with_unfolding_all rfl)

theorem derivative_1613_13 : e1613.diff ⟨13, by decide⟩ = e24429 := (congrArg₂ Expr.smartAdd derivative_1603_13 derivative_1612_13).trans (by with_unfolding_all rfl)

theorem derivative_195_14 : e195.diff ⟨14, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_5_14).trans (by with_unfolding_all rfl)

theorem derivative_1445_14 : e1445.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e195) derivative_2_14) (congrArg (Expr.smartMul e2) derivative_195_14)).trans (by with_unfolding_all rfl)

theorem derivative_192_14 : e192.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_14) (congrArg (Expr.smartMul e6) derivative_6_14)).trans (by with_unfolding_all rfl)

theorem derivative_193_14 : e193.diff ⟨14, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e192 e192)))) derivative_192_14).trans (by with_unfolding_all rfl)

theorem derivative_194_14 : e194.diff ⟨14, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_193_14).trans (by with_unfolding_all rfl)

theorem derivative_1446_14 : e1446.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_1445_14) (congrArg (Expr.smartMul e1445) derivative_194_14)).trans (by with_unfolding_all rfl)

theorem derivative_1447_14 : e1447.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1446_14) (congrArg (Expr.smartMul e1446) derivative_5_14)).trans (by with_unfolding_all rfl)

theorem derivative_1448_14 : e1448.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_14) (congrArg (Expr.smartMul e2) derivative_6_14)).trans (by with_unfolding_all rfl)

theorem derivative_1449_14 : e1449.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1448_14) (congrArg (Expr.smartMul e1448) derivative_7_14)).trans (by with_unfolding_all rfl)

theorem derivative_1450_14 : e1450.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1447_14 derivative_1449_14).trans (by with_unfolding_all rfl)

theorem derivative_1451_14 : e1451.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1450_14) (congrArg (Expr.smartMul e1450) derivative_10_14)).trans (by with_unfolding_all rfl)

theorem derivative_1452_14 : e1452.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1450_14) (congrArg (Expr.smartMul e1450) derivative_8_14)).trans (by with_unfolding_all rfl)

theorem derivative_1453_14 : e1453.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1452_14 derivative_1452_14).trans (by with_unfolding_all rfl)

theorem derivative_204_14 : e204.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_14) (congrArg (Expr.smartMul e30) derivative_13_14)).trans (by with_unfolding_all rfl)

theorem derivative_205_14 : e205.diff ⟨14, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e204 e204)))) derivative_204_14).trans (by with_unfolding_all rfl)

theorem derivative_1454_14 : e1454.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e205) derivative_1453_14) (congrArg (Expr.smartMul e1453) derivative_205_14)).trans (by with_unfolding_all rfl)

theorem derivative_201_14 : e201.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_14) (congrArg (Expr.smartMul e30) derivative_30_14)).trans (by with_unfolding_all rfl)

theorem derivative_202_14 : e202.diff ⟨14, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e201 e201)))) derivative_201_14).trans (by with_unfolding_all rfl)

theorem derivative_203_14 : e203.diff ⟨14, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_202_14).trans (by with_unfolding_all rfl)

theorem derivative_1455_14 : e1455.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e203) derivative_1454_14) (congrArg (Expr.smartMul e1454) derivative_203_14)).trans (by with_unfolding_all rfl)

theorem derivative_1456_14 : e1456.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1455_14) (congrArg (Expr.smartMul e1455) derivative_8_14)).trans (by with_unfolding_all rfl)

theorem derivative_1457_14 : e1457.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1450_14) (congrArg (Expr.smartMul e1450) derivative_31_14)).trans (by with_unfolding_all rfl)

theorem derivative_1458_14 : e1458.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1456_14 derivative_1457_14).trans (by with_unfolding_all rfl)

theorem derivative_1459_14 : e1459.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1458_14) (congrArg (Expr.smartMul e1458) derivative_32_14)).trans (by with_unfolding_all rfl)

theorem derivative_1460_14 : e1460.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1459_14 derivative_1459_14).trans (by with_unfolding_all rfl)

theorem derivative_1461_14 : e1461.diff ⟨14, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1460_14).trans (by with_unfolding_all rfl)

theorem derivative_1462_14 : e1462.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e200) derivative_1461_14) (congrArg (Expr.smartMul e1461) derivative_200_14)).trans (by with_unfolding_all rfl)

theorem derivative_1463_14 : e1463.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e198) derivative_1462_14) (congrArg (Expr.smartMul e1462) derivative_198_14)).trans (by with_unfolding_all rfl)

theorem derivative_1464_14 : e1464.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1463_14) (congrArg (Expr.smartMul e1463) derivative_68_14)).trans (by with_unfolding_all rfl)

theorem derivative_1465_14 : e1465.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1458_14) (congrArg (Expr.smartMul e1458) derivative_67_14)).trans (by with_unfolding_all rfl)

theorem derivative_1466_14 : e1466.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1465_14) (congrArg (Expr.smartMul e1465) derivative_69_14)).trans (by with_unfolding_all rfl)

theorem derivative_1467_14 : e1467.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1464_14 derivative_1466_14).trans (by with_unfolding_all rfl)

theorem derivative_1468_14 : e1468.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1451_14 derivative_1467_14).trans (by with_unfolding_all rfl)

theorem derivative_1469_14 : e1469.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1468_14) (congrArg (Expr.smartMul e1468) derivative_66_14)).trans (by with_unfolding_all rfl)

theorem derivative_1470_14 : e1470.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1462_14) (congrArg (Expr.smartMul e1462) derivative_42_14)).trans (by with_unfolding_all rfl)

theorem derivative_1471_14 : e1471.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1458_14) (congrArg (Expr.smartMul e1458) derivative_26_14)).trans (by with_unfolding_all rfl)

theorem derivative_1472_14 : e1472.diff ⟨14, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1471_14).trans (by with_unfolding_all rfl)

theorem derivative_1473_14 : e1473.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1470_14 derivative_1472_14).trans (by with_unfolding_all rfl)

theorem derivative_1474_14 : e1474.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1473_14) (congrArg (Expr.smartMul e1473) derivative_52_14)).trans (by with_unfolding_all rfl)

theorem derivative_1475_14 : e1475.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1458_14) (congrArg (Expr.smartMul e1458) derivative_42_14)).trans (by with_unfolding_all rfl)

theorem derivative_1476_14 : e1476.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1462_14) (congrArg (Expr.smartMul e1462) derivative_26_14)).trans (by with_unfolding_all rfl)

theorem derivative_1477_14 : e1477.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1475_14 derivative_1476_14).trans (by with_unfolding_all rfl)

theorem derivative_1478_14 : e1478.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1477_14) (congrArg (Expr.smartMul e1477) derivative_45_14)).trans (by with_unfolding_all rfl)

theorem derivative_1479_14 : e1479.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1478_14 derivative_1478_14).trans (by with_unfolding_all rfl)

theorem derivative_1480_14 : e1480.diff ⟨14, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1479_14).trans (by with_unfolding_all rfl)

theorem derivative_1481_14 : e1481.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1480_14) (congrArg (Expr.smartMul e1480) derivative_227_14)).trans (by with_unfolding_all rfl)

theorem derivative_1482_14 : e1482.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1481_14) (congrArg (Expr.smartMul e1481) derivative_42_14)).trans (by with_unfolding_all rfl)

theorem derivative_1483_14 : e1483.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1477_14) (congrArg (Expr.smartMul e1477) derivative_26_14)).trans (by with_unfolding_all rfl)

theorem derivative_1484_14 : e1484.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1482_14 derivative_1483_14).trans (by with_unfolding_all rfl)

theorem derivative_1485_14 : e1485.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1484_14) (congrArg (Expr.smartMul e1484) derivative_56_14)).trans (by with_unfolding_all rfl)

theorem derivative_1486_14 : e1486.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1474_14 derivative_1485_14).trans (by with_unfolding_all rfl)

theorem derivative_1487_14 : e1487.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e208) derivative_1486_14) (congrArg (Expr.smartMul e1486) derivative_208_14)).trans (by with_unfolding_all rfl)

theorem derivative_1488_14 : e1488.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1487_14) (congrArg (Expr.smartMul e1487) derivative_63_14)).trans (by with_unfolding_all rfl)

theorem derivative_1489_14 : e1489.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1481_14) (congrArg (Expr.smartMul e1481) derivative_38_14)).trans (by with_unfolding_all rfl)

theorem derivative_1490_14 : e1490.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1462_14) (congrArg (Expr.smartMul e1462) derivative_49_14)).trans (by with_unfolding_all rfl)

theorem derivative_1491_14 : e1491.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1489_14 derivative_1490_14).trans (by with_unfolding_all rfl)

theorem derivative_1492_14 : e1492.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1491_14) (congrArg (Expr.smartMul e1491) derivative_65_14)).trans (by with_unfolding_all rfl)

theorem derivative_1493_14 : e1493.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1488_14 derivative_1492_14).trans (by with_unfolding_all rfl)

theorem derivative_1494_14 : e1494.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1493_14) (congrArg (Expr.smartMul e1493) derivative_71_14)).trans (by with_unfolding_all rfl)

theorem derivative_1495_14 : e1495.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1469_14 derivative_1494_14).trans (by with_unfolding_all rfl)

theorem derivative_1496_14 : e1496.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1484_14) (congrArg (Expr.smartMul e1484) derivative_251_14)).trans (by with_unfolding_all rfl)

theorem derivative_1497_14 : e1497.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1496_14) (congrArg (Expr.smartMul e1496) derivative_60_14)).trans (by with_unfolding_all rfl)

theorem derivative_1498_14 : e1498.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1477_14) (congrArg (Expr.smartMul e1477) derivative_42_14)).trans (by with_unfolding_all rfl)

theorem derivative_1499_14 : e1499.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1481_14) (congrArg (Expr.smartMul e1481) derivative_26_14)).trans (by with_unfolding_all rfl)

theorem derivative_1500_14 : e1500.diff ⟨14, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1499_14).trans (by with_unfolding_all rfl)

theorem derivative_1501_14 : e1501.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1498_14 derivative_1500_14).trans (by with_unfolding_all rfl)

theorem derivative_1502_14 : e1502.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1501_14) (congrArg (Expr.smartMul e1501) derivative_61_14)).trans (by with_unfolding_all rfl)

theorem derivative_1503_14 : e1503.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1497_14 derivative_1502_14).trans (by with_unfolding_all rfl)

theorem derivative_1504_14 : e1504.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1503_14) (congrArg (Expr.smartMul e1503) derivative_73_14)).trans (by with_unfolding_all rfl)

theorem derivative_1505_14 : e1505.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1495_14 derivative_1504_14).trans (by with_unfolding_all rfl)

theorem derivative_1506_14 : e1506.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1503_14) (congrArg (Expr.smartMul e1503) derivative_62_14)).trans (by with_unfolding_all rfl)

theorem derivative_1507_14 : e1507.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1506_14 derivative_1506_14).trans (by with_unfolding_all rfl)

theorem derivative_1508_14 : e1508.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e275) derivative_1507_14) (congrArg (Expr.smartMul e1507) derivative_275_14)).trans (by with_unfolding_all rfl)

theorem derivative_1509_14 : e1509.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e273) derivative_1508_14) (congrArg (Expr.smartMul e1508) derivative_273_14)).trans (by with_unfolding_all rfl)

theorem derivative_1510_14 : e1510.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1509_14) (congrArg (Expr.smartMul e1509) derivative_62_14)).trans (by with_unfolding_all rfl)

theorem derivative_1511_14 : e1511.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1503_14) (congrArg (Expr.smartMul e1503) derivative_90_14)).trans (by with_unfolding_all rfl)

theorem derivative_1512_14 : e1512.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1510_14 derivative_1511_14).trans (by with_unfolding_all rfl)

theorem derivative_1513_14 : e1513.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1512_14) (congrArg (Expr.smartMul e1512) derivative_91_14)).trans (by with_unfolding_all rfl)

theorem derivative_1514_14 : e1514.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1513_14 derivative_1513_14).trans (by with_unfolding_all rfl)

theorem derivative_1515_14 : e1515.diff ⟨14, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1514_14).trans (by with_unfolding_all rfl)

theorem derivative_1516_14 : e1516.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e270) derivative_1515_14) (congrArg (Expr.smartMul e1515) derivative_270_14)).trans (by with_unfolding_all rfl)

theorem derivative_1517_14 : e1517.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e268) derivative_1516_14) (congrArg (Expr.smartMul e1516) derivative_268_14)).trans (by with_unfolding_all rfl)

theorem derivative_1518_14 : e1518.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1517_14) (congrArg (Expr.smartMul e1517) derivative_126_14)).trans (by with_unfolding_all rfl)

theorem derivative_1519_14 : e1519.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1512_14) (congrArg (Expr.smartMul e1512) derivative_67_14)).trans (by with_unfolding_all rfl)

theorem derivative_1520_14 : e1520.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1519_14) (congrArg (Expr.smartMul e1519) derivative_127_14)).trans (by with_unfolding_all rfl)

theorem derivative_1521_14 : e1521.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1518_14 derivative_1520_14).trans (by with_unfolding_all rfl)

theorem derivative_1522_14 : e1522.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1505_14 derivative_1521_14).trans (by with_unfolding_all rfl)

theorem derivative_1523_14 : e1523.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1522_14) (congrArg (Expr.smartMul e1522) derivative_125_14)).trans (by with_unfolding_all rfl)

theorem derivative_1524_14 : e1524.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1516_14) (congrArg (Expr.smartMul e1516) derivative_101_14)).trans (by with_unfolding_all rfl)

theorem derivative_1525_14 : e1525.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1512_14) (congrArg (Expr.smartMul e1512) derivative_86_14)).trans (by with_unfolding_all rfl)

theorem derivative_1526_14 : e1526.diff ⟨14, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1525_14).trans (by with_unfolding_all rfl)

theorem derivative_1527_14 : e1527.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1524_14 derivative_1526_14).trans (by with_unfolding_all rfl)

theorem derivative_1528_14 : e1528.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1527_14) (congrArg (Expr.smartMul e1527) derivative_111_14)).trans (by with_unfolding_all rfl)

theorem derivative_1529_14 : e1529.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1512_14) (congrArg (Expr.smartMul e1512) derivative_101_14)).trans (by with_unfolding_all rfl)

theorem derivative_1530_14 : e1530.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1516_14) (congrArg (Expr.smartMul e1516) derivative_86_14)).trans (by with_unfolding_all rfl)

theorem derivative_1531_14 : e1531.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1529_14 derivative_1530_14).trans (by with_unfolding_all rfl)

theorem derivative_1532_14 : e1532.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1531_14) (congrArg (Expr.smartMul e1531) derivative_104_14)).trans (by with_unfolding_all rfl)

theorem derivative_1533_14 : e1533.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1532_14 derivative_1532_14).trans (by with_unfolding_all rfl)

theorem derivative_1534_14 : e1534.diff ⟨14, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1533_14).trans (by with_unfolding_all rfl)

theorem derivative_1535_14 : e1535.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e307) derivative_1534_14) (congrArg (Expr.smartMul e1534) derivative_307_14)).trans (by with_unfolding_all rfl)

theorem derivative_1536_14 : e1536.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1535_14) (congrArg (Expr.smartMul e1535) derivative_101_14)).trans (by with_unfolding_all rfl)

theorem derivative_1537_14 : e1537.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1531_14) (congrArg (Expr.smartMul e1531) derivative_86_14)).trans (by with_unfolding_all rfl)

theorem derivative_1538_14 : e1538.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1536_14 derivative_1537_14).trans (by with_unfolding_all rfl)

theorem derivative_1539_14 : e1539.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1538_14) (congrArg (Expr.smartMul e1538) derivative_115_14)).trans (by with_unfolding_all rfl)

theorem derivative_1540_14 : e1540.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1528_14 derivative_1539_14).trans (by with_unfolding_all rfl)

theorem derivative_1541_14 : e1541.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e296) derivative_1540_14) (congrArg (Expr.smartMul e1540) derivative_296_14)).trans (by with_unfolding_all rfl)

theorem derivative_1542_14 : e1542.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1541_14) (congrArg (Expr.smartMul e1541) derivative_122_14)).trans (by with_unfolding_all rfl)

theorem derivative_1543_14 : e1543.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1535_14) (congrArg (Expr.smartMul e1535) derivative_97_14)).trans (by with_unfolding_all rfl)

theorem derivative_1544_14 : e1544.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1516_14) (congrArg (Expr.smartMul e1516) derivative_108_14)).trans (by with_unfolding_all rfl)

theorem derivative_1545_14 : e1545.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1543_14 derivative_1544_14).trans (by with_unfolding_all rfl)

theorem derivative_1546_14 : e1546.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1545_14) (congrArg (Expr.smartMul e1545) derivative_124_14)).trans (by with_unfolding_all rfl)

theorem derivative_1547_14 : e1547.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1542_14 derivative_1546_14).trans (by with_unfolding_all rfl)

theorem derivative_1548_14 : e1548.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1547_14) (congrArg (Expr.smartMul e1547) derivative_129_14)).trans (by with_unfolding_all rfl)

theorem derivative_1549_14 : e1549.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1523_14 derivative_1548_14).trans (by with_unfolding_all rfl)

theorem derivative_1550_14 : e1550.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e331) derivative_1538_14) (congrArg (Expr.smartMul e1538) derivative_331_14)).trans (by with_unfolding_all rfl)

theorem derivative_1551_14 : e1551.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1550_14) (congrArg (Expr.smartMul e1550) derivative_119_14)).trans (by with_unfolding_all rfl)

theorem derivative_1552_14 : e1552.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1531_14) (congrArg (Expr.smartMul e1531) derivative_101_14)).trans (by with_unfolding_all rfl)

theorem derivative_1553_14 : e1553.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1535_14) (congrArg (Expr.smartMul e1535) derivative_86_14)).trans (by with_unfolding_all rfl)

theorem derivative_1554_14 : e1554.diff ⟨14, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1553_14).trans (by with_unfolding_all rfl)

theorem derivative_1555_14 : e1555.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1552_14 derivative_1554_14).trans (by with_unfolding_all rfl)

theorem derivative_1556_14 : e1556.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1555_14) (congrArg (Expr.smartMul e1555) derivative_120_14)).trans (by with_unfolding_all rfl)

theorem derivative_1557_14 : e1557.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1551_14 derivative_1556_14).trans (by with_unfolding_all rfl)

theorem derivative_1558_14 : e1558.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1557_14) (congrArg (Expr.smartMul e1557) derivative_73_14)).trans (by with_unfolding_all rfl)

theorem derivative_1559_14 : e1559.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1549_14 derivative_1558_14).trans (by with_unfolding_all rfl)

theorem derivative_1560_14 : e1560.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1557_14) (congrArg (Expr.smartMul e1557) derivative_121_14)).trans (by with_unfolding_all rfl)

theorem derivative_1561_14 : e1561.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1560_14 derivative_1560_14).trans (by with_unfolding_all rfl)

theorem derivative_1562_14 : e1562.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e351) derivative_1561_14) (congrArg (Expr.smartMul e1561) derivative_351_14)).trans (by with_unfolding_all rfl)

theorem derivative_1563_14 : e1563.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e349) derivative_1562_14) (congrArg (Expr.smartMul e1562) derivative_349_14)).trans (by with_unfolding_all rfl)

theorem derivative_1564_14 : e1564.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1563_14) (congrArg (Expr.smartMul e1563) derivative_121_14)).trans (by with_unfolding_all rfl)

theorem derivative_1565_14 : e1565.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1557_14) (congrArg (Expr.smartMul e1557) derivative_147_14)).trans (by with_unfolding_all rfl)

theorem derivative_1566_14 : e1566.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1564_14 derivative_1565_14).trans (by with_unfolding_all rfl)

theorem derivative_1567_14 : e1567.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1566_14) (congrArg (Expr.smartMul e1566) derivative_148_14)).trans (by with_unfolding_all rfl)

theorem derivative_1568_14 : e1568.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1567_14 derivative_1567_14).trans (by with_unfolding_all rfl)

theorem derivative_1569_14 : e1569.diff ⟨14, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1568_14).trans (by with_unfolding_all rfl)

theorem derivative_1570_14 : e1570.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e346) derivative_1569_14) (congrArg (Expr.smartMul e1569) derivative_346_14)).trans (by with_unfolding_all rfl)

theorem derivative_1571_14 : e1571.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e344) derivative_1570_14) (congrArg (Expr.smartMul e1570) derivative_344_14)).trans (by with_unfolding_all rfl)

theorem derivative_1572_14 : e1572.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1571_14) (congrArg (Expr.smartMul e1571) derivative_183_14)).trans (by with_unfolding_all rfl)

theorem derivative_1573_14 : e1573.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1566_14) (congrArg (Expr.smartMul e1566) derivative_67_14)).trans (by with_unfolding_all rfl)

theorem derivative_1574_14 : e1574.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1573_14) (congrArg (Expr.smartMul e1573) derivative_184_14)).trans (by with_unfolding_all rfl)

theorem derivative_1575_14 : e1575.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1572_14 derivative_1574_14).trans (by with_unfolding_all rfl)

theorem derivative_1576_14 : e1576.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1559_14 derivative_1575_14).trans (by with_unfolding_all rfl)

theorem derivative_1577_14 : e1577.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1576_14) (congrArg (Expr.smartMul e1576) derivative_182_14)).trans (by with_unfolding_all rfl)

theorem derivative_1578_14 : e1578.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1570_14) (congrArg (Expr.smartMul e1570) derivative_158_14)).trans (by with_unfolding_all rfl)

theorem derivative_1579_14 : e1579.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1566_14) (congrArg (Expr.smartMul e1566) derivative_143_14)).trans (by with_unfolding_all rfl)

theorem derivative_1580_14 : e1580.diff ⟨14, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1579_14).trans (by with_unfolding_all rfl)

theorem derivative_1581_14 : e1581.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1578_14 derivative_1580_14).trans (by with_unfolding_all rfl)

theorem derivative_1582_14 : e1582.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1581_14) (congrArg (Expr.smartMul e1581) derivative_168_14)).trans (by with_unfolding_all rfl)

theorem derivative_1583_14 : e1583.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1566_14) (congrArg (Expr.smartMul e1566) derivative_158_14)).trans (by with_unfolding_all rfl)

theorem derivative_1584_14 : e1584.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1570_14) (congrArg (Expr.smartMul e1570) derivative_143_14)).trans (by with_unfolding_all rfl)

theorem derivative_1585_14 : e1585.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1583_14 derivative_1584_14).trans (by with_unfolding_all rfl)

theorem derivative_1586_14 : e1586.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1585_14) (congrArg (Expr.smartMul e1585) derivative_161_14)).trans (by with_unfolding_all rfl)

theorem derivative_1587_14 : e1587.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1586_14 derivative_1586_14).trans (by with_unfolding_all rfl)

theorem derivative_1588_14 : e1588.diff ⟨14, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1587_14).trans (by with_unfolding_all rfl)

theorem derivative_1589_14 : e1589.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e383) derivative_1588_14) (congrArg (Expr.smartMul e1588) derivative_383_14)).trans (by with_unfolding_all rfl)

theorem derivative_1590_14 : e1590.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1589_14) (congrArg (Expr.smartMul e1589) derivative_158_14)).trans (by with_unfolding_all rfl)

theorem derivative_1591_14 : e1591.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1585_14) (congrArg (Expr.smartMul e1585) derivative_143_14)).trans (by with_unfolding_all rfl)

theorem derivative_1592_14 : e1592.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1590_14 derivative_1591_14).trans (by with_unfolding_all rfl)

theorem derivative_1593_14 : e1593.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1592_14) (congrArg (Expr.smartMul e1592) derivative_172_14)).trans (by with_unfolding_all rfl)

theorem derivative_1594_14 : e1594.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1582_14 derivative_1593_14).trans (by with_unfolding_all rfl)

theorem derivative_1595_14 : e1595.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e372) derivative_1594_14) (congrArg (Expr.smartMul e1594) derivative_372_14)).trans (by with_unfolding_all rfl)

theorem derivative_1596_14 : e1596.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1595_14) (congrArg (Expr.smartMul e1595) derivative_179_14)).trans (by with_unfolding_all rfl)

theorem derivative_1597_14 : e1597.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1589_14) (congrArg (Expr.smartMul e1589) derivative_154_14)).trans (by with_unfolding_all rfl)

theorem derivative_1598_14 : e1598.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1570_14) (congrArg (Expr.smartMul e1570) derivative_165_14)).trans (by with_unfolding_all rfl)

theorem derivative_1599_14 : e1599.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1597_14 derivative_1598_14).trans (by with_unfolding_all rfl)

theorem derivative_1600_14 : e1600.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1599_14) (congrArg (Expr.smartMul e1599) derivative_181_14)).trans (by with_unfolding_all rfl)

theorem derivative_1601_14 : e1601.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1596_14 derivative_1600_14).trans (by with_unfolding_all rfl)

theorem derivative_1602_14 : e1602.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1601_14) (congrArg (Expr.smartMul e1601) derivative_186_14)).trans (by with_unfolding_all rfl)

theorem derivative_1603_14 : e1603.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1577_14 derivative_1602_14).trans (by with_unfolding_all rfl)

theorem derivative_1604_14 : e1604.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e407) derivative_1592_14) (congrArg (Expr.smartMul e1592) derivative_407_14)).trans (by with_unfolding_all rfl)

theorem derivative_1605_14 : e1605.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1604_14) (congrArg (Expr.smartMul e1604) derivative_176_14)).trans (by with_unfolding_all rfl)

theorem derivative_1606_14 : e1606.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1585_14) (congrArg (Expr.smartMul e1585) derivative_158_14)).trans (by with_unfolding_all rfl)

theorem derivative_1607_14 : e1607.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1589_14) (congrArg (Expr.smartMul e1589) derivative_143_14)).trans (by with_unfolding_all rfl)

theorem derivative_1608_14 : e1608.diff ⟨14, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1607_14).trans (by with_unfolding_all rfl)

theorem derivative_1609_14 : e1609.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1606_14 derivative_1608_14).trans (by with_unfolding_all rfl)

theorem derivative_1610_14 : e1610.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1609_14) (congrArg (Expr.smartMul e1609) derivative_177_14)).trans (by with_unfolding_all rfl)

theorem derivative_1611_14 : e1611.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1605_14 derivative_1610_14).trans (by with_unfolding_all rfl)

theorem derivative_1612_14 : e1612.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1611_14) (congrArg (Expr.smartMul e1611) derivative_188_14)).trans (by with_unfolding_all rfl)

theorem derivative_1613_14 : e1613.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1603_14 derivative_1612_14).trans (by with_unfolding_all rfl)

theorem derivative_195_15 : e195.diff ⟨15, by decide⟩ = e24430 := (congrArg Expr.smartNeg derivative_5_15).trans (by with_unfolding_all rfl)

theorem derivative_1445_15 : e1445.diff ⟨15, by decide⟩ = e24431 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e195) derivative_2_15) (congrArg (Expr.smartMul e2) derivative_195_15)).trans (by with_unfolding_all rfl)

theorem derivative_192_15 : e192.diff ⟨15, by decide⟩ = e24434 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_15) (congrArg (Expr.smartMul e6) derivative_6_15)).trans (by with_unfolding_all rfl)

theorem derivative_193_15 : e193.diff ⟨15, by decide⟩ = e24435 := (congrArg (Expr.smartMul (.neg (.inv (.mul e192 e192)))) derivative_192_15).trans (by with_unfolding_all rfl)

theorem derivative_194_15 : e194.diff ⟨15, by decide⟩ = e24436 := (congrArg Expr.smartNeg derivative_193_15).trans (by with_unfolding_all rfl)

theorem derivative_1446_15 : e1446.diff ⟨15, by decide⟩ = e24438 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_1445_15) (congrArg (Expr.smartMul e1445) derivative_194_15)).trans (by with_unfolding_all rfl)

theorem derivative_1447_15 : e1447.diff ⟨15, by decide⟩ = e24441 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1446_15) (congrArg (Expr.smartMul e1446) derivative_5_15)).trans (by with_unfolding_all rfl)

theorem derivative_1448_15 : e1448.diff ⟨15, by decide⟩ = e24442 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_15) (congrArg (Expr.smartMul e2) derivative_6_15)).trans (by with_unfolding_all rfl)

theorem derivative_1449_15 : e1449.diff ⟨15, by decide⟩ = e24445 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1448_15) (congrArg (Expr.smartMul e1448) derivative_7_15)).trans (by with_unfolding_all rfl)

theorem derivative_1450_15 : e1450.diff ⟨15, by decide⟩ = e24446 := (congrArg₂ Expr.smartAdd derivative_1447_15 derivative_1449_15).trans (by with_unfolding_all rfl)

theorem derivative_1451_15 : e1451.diff ⟨15, by decide⟩ = e24447 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1450_15) (congrArg (Expr.smartMul e1450) derivative_10_15)).trans (by with_unfolding_all rfl)

theorem derivative_1452_15 : e1452.diff ⟨15, by decide⟩ = e24450 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1450_15) (congrArg (Expr.smartMul e1450) derivative_8_15)).trans (by with_unfolding_all rfl)

theorem derivative_1453_15 : e1453.diff ⟨15, by decide⟩ = e24451 := (congrArg₂ Expr.smartAdd derivative_1452_15 derivative_1452_15).trans (by with_unfolding_all rfl)

theorem derivative_204_15 : e204.diff ⟨15, by decide⟩ = e24453 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_15) (congrArg (Expr.smartMul e30) derivative_13_15)).trans (by with_unfolding_all rfl)

theorem derivative_205_15 : e205.diff ⟨15, by decide⟩ = e24454 := (congrArg (Expr.smartMul (.neg (.inv (.mul e204 e204)))) derivative_204_15).trans (by with_unfolding_all rfl)

theorem derivative_1454_15 : e1454.diff ⟨15, by decide⟩ = e24456 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e205) derivative_1453_15) (congrArg (Expr.smartMul e1453) derivative_205_15)).trans (by with_unfolding_all rfl)

theorem derivative_201_15 : e201.diff ⟨15, by decide⟩ = e24459 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_15) (congrArg (Expr.smartMul e30) derivative_30_15)).trans (by with_unfolding_all rfl)

theorem derivative_202_15 : e202.diff ⟨15, by decide⟩ = e24460 := (congrArg (Expr.smartMul (.neg (.inv (.mul e201 e201)))) derivative_201_15).trans (by with_unfolding_all rfl)

theorem derivative_203_15 : e203.diff ⟨15, by decide⟩ = e24461 := (congrArg Expr.smartNeg derivative_202_15).trans (by with_unfolding_all rfl)

theorem derivative_1455_15 : e1455.diff ⟨15, by decide⟩ = e24463 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e203) derivative_1454_15) (congrArg (Expr.smartMul e1454) derivative_203_15)).trans (by with_unfolding_all rfl)

theorem derivative_1456_15 : e1456.diff ⟨15, by decide⟩ = e24466 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1455_15) (congrArg (Expr.smartMul e1455) derivative_8_15)).trans (by with_unfolding_all rfl)

theorem derivative_1457_15 : e1457.diff ⟨15, by decide⟩ = e24469 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1450_15) (congrArg (Expr.smartMul e1450) derivative_31_15)).trans (by with_unfolding_all rfl)

theorem derivative_1458_15 : e1458.diff ⟨15, by decide⟩ = e24470 := (congrArg₂ Expr.smartAdd derivative_1456_15 derivative_1457_15).trans (by with_unfolding_all rfl)

theorem derivative_1459_15 : e1459.diff ⟨15, by decide⟩ = e24473 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1458_15) (congrArg (Expr.smartMul e1458) derivative_32_15)).trans (by with_unfolding_all rfl)

theorem derivative_1460_15 : e1460.diff ⟨15, by decide⟩ = e24474 := (congrArg₂ Expr.smartAdd derivative_1459_15 derivative_1459_15).trans (by with_unfolding_all rfl)

theorem derivative_1461_15 : e1461.diff ⟨15, by decide⟩ = e24475 := (congrArg Expr.smartNeg derivative_1460_15).trans (by with_unfolding_all rfl)

theorem derivative_1462_15 : e1462.diff ⟨15, by decide⟩ = e24478 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e200) derivative_1461_15) (congrArg (Expr.smartMul e1461) derivative_200_15)).trans (by with_unfolding_all rfl)

theorem derivative_1463_15 : e1463.diff ⟨15, by decide⟩ = e24481 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e198) derivative_1462_15) (congrArg (Expr.smartMul e1462) derivative_198_15)).trans (by with_unfolding_all rfl)

theorem derivative_1464_15 : e1464.diff ⟨15, by decide⟩ = e24484 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1463_15) (congrArg (Expr.smartMul e1463) derivative_68_15)).trans (by with_unfolding_all rfl)

theorem derivative_1465_15 : e1465.diff ⟨15, by decide⟩ = e24485 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1458_15) (congrArg (Expr.smartMul e1458) derivative_67_15)).trans (by with_unfolding_all rfl)

theorem derivative_1466_15 : e1466.diff ⟨15, by decide⟩ = e24488 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1465_15) (congrArg (Expr.smartMul e1465) derivative_69_15)).trans (by with_unfolding_all rfl)

theorem derivative_1467_15 : e1467.diff ⟨15, by decide⟩ = e24489 := (congrArg₂ Expr.smartAdd derivative_1464_15 derivative_1466_15).trans (by with_unfolding_all rfl)

theorem derivative_1468_15 : e1468.diff ⟨15, by decide⟩ = e24490 := (congrArg₂ Expr.smartAdd derivative_1451_15 derivative_1467_15).trans (by with_unfolding_all rfl)

theorem derivative_1469_15 : e1469.diff ⟨15, by decide⟩ = e24493 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1468_15) (congrArg (Expr.smartMul e1468) derivative_66_15)).trans (by with_unfolding_all rfl)

theorem derivative_1470_15 : e1470.diff ⟨15, by decide⟩ = e24494 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1462_15) (congrArg (Expr.smartMul e1462) derivative_42_15)).trans (by with_unfolding_all rfl)

theorem derivative_1471_15 : e1471.diff ⟨15, by decide⟩ = e24495 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1458_15) (congrArg (Expr.smartMul e1458) derivative_26_15)).trans (by with_unfolding_all rfl)

theorem derivative_1472_15 : e1472.diff ⟨15, by decide⟩ = e24496 := (congrArg Expr.smartNeg derivative_1471_15).trans (by with_unfolding_all rfl)

theorem derivative_1473_15 : e1473.diff ⟨15, by decide⟩ = e24497 := (congrArg₂ Expr.smartAdd derivative_1470_15 derivative_1472_15).trans (by with_unfolding_all rfl)

theorem derivative_1474_15 : e1474.diff ⟨15, by decide⟩ = e24500 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1473_15) (congrArg (Expr.smartMul e1473) derivative_52_15)).trans (by with_unfolding_all rfl)

theorem derivative_1475_15 : e1475.diff ⟨15, by decide⟩ = e24501 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1458_15) (congrArg (Expr.smartMul e1458) derivative_42_15)).trans (by with_unfolding_all rfl)

theorem derivative_1476_15 : e1476.diff ⟨15, by decide⟩ = e24502 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1462_15) (congrArg (Expr.smartMul e1462) derivative_26_15)).trans (by with_unfolding_all rfl)

theorem derivative_1477_15 : e1477.diff ⟨15, by decide⟩ = e24503 := (congrArg₂ Expr.smartAdd derivative_1475_15 derivative_1476_15).trans (by with_unfolding_all rfl)

theorem derivative_1478_15 : e1478.diff ⟨15, by decide⟩ = e24506 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1477_15) (congrArg (Expr.smartMul e1477) derivative_45_15)).trans (by with_unfolding_all rfl)

theorem derivative_1479_15 : e1479.diff ⟨15, by decide⟩ = e24507 := (congrArg₂ Expr.smartAdd derivative_1478_15 derivative_1478_15).trans (by with_unfolding_all rfl)

theorem derivative_1480_15 : e1480.diff ⟨15, by decide⟩ = e24508 := (congrArg Expr.smartNeg derivative_1479_15).trans (by with_unfolding_all rfl)

theorem derivative_1481_15 : e1481.diff ⟨15, by decide⟩ = e24511 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1480_15) (congrArg (Expr.smartMul e1480) derivative_227_15)).trans (by with_unfolding_all rfl)

theorem derivative_1482_15 : e1482.diff ⟨15, by decide⟩ = e24512 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1481_15) (congrArg (Expr.smartMul e1481) derivative_42_15)).trans (by with_unfolding_all rfl)

theorem derivative_1483_15 : e1483.diff ⟨15, by decide⟩ = e24513 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1477_15) (congrArg (Expr.smartMul e1477) derivative_26_15)).trans (by with_unfolding_all rfl)

theorem derivative_1484_15 : e1484.diff ⟨15, by decide⟩ = e24514 := (congrArg₂ Expr.smartAdd derivative_1482_15 derivative_1483_15).trans (by with_unfolding_all rfl)

theorem derivative_1485_15 : e1485.diff ⟨15, by decide⟩ = e24517 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1484_15) (congrArg (Expr.smartMul e1484) derivative_56_15)).trans (by with_unfolding_all rfl)

theorem derivative_1486_15 : e1486.diff ⟨15, by decide⟩ = e24518 := (congrArg₂ Expr.smartAdd derivative_1474_15 derivative_1485_15).trans (by with_unfolding_all rfl)

theorem derivative_1487_15 : e1487.diff ⟨15, by decide⟩ = e24521 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e208) derivative_1486_15) (congrArg (Expr.smartMul e1486) derivative_208_15)).trans (by with_unfolding_all rfl)

theorem derivative_1488_15 : e1488.diff ⟨15, by decide⟩ = e24524 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1487_15) (congrArg (Expr.smartMul e1487) derivative_63_15)).trans (by with_unfolding_all rfl)

theorem derivative_1489_15 : e1489.diff ⟨15, by decide⟩ = e24527 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1481_15) (congrArg (Expr.smartMul e1481) derivative_38_15)).trans (by with_unfolding_all rfl)

theorem derivative_1490_15 : e1490.diff ⟨15, by decide⟩ = e24530 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1462_15) (congrArg (Expr.smartMul e1462) derivative_49_15)).trans (by with_unfolding_all rfl)

theorem derivative_1491_15 : e1491.diff ⟨15, by decide⟩ = e24531 := (congrArg₂ Expr.smartAdd derivative_1489_15 derivative_1490_15).trans (by with_unfolding_all rfl)

theorem derivative_1492_15 : e1492.diff ⟨15, by decide⟩ = e24534 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1491_15) (congrArg (Expr.smartMul e1491) derivative_65_15)).trans (by with_unfolding_all rfl)

theorem derivative_1493_15 : e1493.diff ⟨15, by decide⟩ = e24535 := (congrArg₂ Expr.smartAdd derivative_1488_15 derivative_1492_15).trans (by with_unfolding_all rfl)

theorem derivative_1494_15 : e1494.diff ⟨15, by decide⟩ = e24538 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1493_15) (congrArg (Expr.smartMul e1493) derivative_71_15)).trans (by with_unfolding_all rfl)

theorem derivative_1495_15 : e1495.diff ⟨15, by decide⟩ = e24539 := (congrArg₂ Expr.smartAdd derivative_1469_15 derivative_1494_15).trans (by with_unfolding_all rfl)

theorem derivative_1496_15 : e1496.diff ⟨15, by decide⟩ = e24542 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1484_15) (congrArg (Expr.smartMul e1484) derivative_251_15)).trans (by with_unfolding_all rfl)

theorem derivative_1497_15 : e1497.diff ⟨15, by decide⟩ = e24545 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1496_15) (congrArg (Expr.smartMul e1496) derivative_60_15)).trans (by with_unfolding_all rfl)

theorem derivative_1498_15 : e1498.diff ⟨15, by decide⟩ = e24546 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1477_15) (congrArg (Expr.smartMul e1477) derivative_42_15)).trans (by with_unfolding_all rfl)

theorem derivative_1499_15 : e1499.diff ⟨15, by decide⟩ = e24547 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1481_15) (congrArg (Expr.smartMul e1481) derivative_26_15)).trans (by with_unfolding_all rfl)

theorem derivative_1500_15 : e1500.diff ⟨15, by decide⟩ = e24548 := (congrArg Expr.smartNeg derivative_1499_15).trans (by with_unfolding_all rfl)

theorem derivative_1501_15 : e1501.diff ⟨15, by decide⟩ = e24549 := (congrArg₂ Expr.smartAdd derivative_1498_15 derivative_1500_15).trans (by with_unfolding_all rfl)

theorem derivative_1502_15 : e1502.diff ⟨15, by decide⟩ = e24552 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1501_15) (congrArg (Expr.smartMul e1501) derivative_61_15)).trans (by with_unfolding_all rfl)

theorem derivative_1503_15 : e1503.diff ⟨15, by decide⟩ = e24553 := (congrArg₂ Expr.smartAdd derivative_1497_15 derivative_1502_15).trans (by with_unfolding_all rfl)

theorem derivative_1504_15 : e1504.diff ⟨15, by decide⟩ = e24554 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1503_15) (congrArg (Expr.smartMul e1503) derivative_73_15)).trans (by with_unfolding_all rfl)

theorem derivative_1505_15 : e1505.diff ⟨15, by decide⟩ = e24555 := (congrArg₂ Expr.smartAdd derivative_1495_15 derivative_1504_15).trans (by with_unfolding_all rfl)

theorem derivative_1506_15 : e1506.diff ⟨15, by decide⟩ = e24558 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1503_15) (congrArg (Expr.smartMul e1503) derivative_62_15)).trans (by with_unfolding_all rfl)

theorem derivative_1507_15 : e1507.diff ⟨15, by decide⟩ = e24559 := (congrArg₂ Expr.smartAdd derivative_1506_15 derivative_1506_15).trans (by with_unfolding_all rfl)

theorem derivative_1508_15 : e1508.diff ⟨15, by decide⟩ = e24562 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e275) derivative_1507_15) (congrArg (Expr.smartMul e1507) derivative_275_15)).trans (by with_unfolding_all rfl)

theorem derivative_1509_15 : e1509.diff ⟨15, by decide⟩ = e24565 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e273) derivative_1508_15) (congrArg (Expr.smartMul e1508) derivative_273_15)).trans (by with_unfolding_all rfl)

theorem derivative_1510_15 : e1510.diff ⟨15, by decide⟩ = e24568 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1509_15) (congrArg (Expr.smartMul e1509) derivative_62_15)).trans (by with_unfolding_all rfl)

theorem derivative_1511_15 : e1511.diff ⟨15, by decide⟩ = e24571 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1503_15) (congrArg (Expr.smartMul e1503) derivative_90_15)).trans (by with_unfolding_all rfl)

theorem derivative_1512_15 : e1512.diff ⟨15, by decide⟩ = e24572 := (congrArg₂ Expr.smartAdd derivative_1510_15 derivative_1511_15).trans (by with_unfolding_all rfl)

theorem derivative_1513_15 : e1513.diff ⟨15, by decide⟩ = e24575 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1512_15) (congrArg (Expr.smartMul e1512) derivative_91_15)).trans (by with_unfolding_all rfl)

theorem derivative_1514_15 : e1514.diff ⟨15, by decide⟩ = e24576 := (congrArg₂ Expr.smartAdd derivative_1513_15 derivative_1513_15).trans (by with_unfolding_all rfl)

theorem derivative_1515_15 : e1515.diff ⟨15, by decide⟩ = e24577 := (congrArg Expr.smartNeg derivative_1514_15).trans (by with_unfolding_all rfl)

theorem derivative_1516_15 : e1516.diff ⟨15, by decide⟩ = e24580 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e270) derivative_1515_15) (congrArg (Expr.smartMul e1515) derivative_270_15)).trans (by with_unfolding_all rfl)

theorem derivative_1517_15 : e1517.diff ⟨15, by decide⟩ = e24583 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e268) derivative_1516_15) (congrArg (Expr.smartMul e1516) derivative_268_15)).trans (by with_unfolding_all rfl)

theorem derivative_1518_15 : e1518.diff ⟨15, by decide⟩ = e24586 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1517_15) (congrArg (Expr.smartMul e1517) derivative_126_15)).trans (by with_unfolding_all rfl)

theorem derivative_1519_15 : e1519.diff ⟨15, by decide⟩ = e24587 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1512_15) (congrArg (Expr.smartMul e1512) derivative_67_15)).trans (by with_unfolding_all rfl)

theorem derivative_1520_15 : e1520.diff ⟨15, by decide⟩ = e24590 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1519_15) (congrArg (Expr.smartMul e1519) derivative_127_15)).trans (by with_unfolding_all rfl)

theorem derivative_1521_15 : e1521.diff ⟨15, by decide⟩ = e24591 := (congrArg₂ Expr.smartAdd derivative_1518_15 derivative_1520_15).trans (by with_unfolding_all rfl)

theorem derivative_1522_15 : e1522.diff ⟨15, by decide⟩ = e24592 := (congrArg₂ Expr.smartAdd derivative_1505_15 derivative_1521_15).trans (by with_unfolding_all rfl)

theorem derivative_1523_15 : e1523.diff ⟨15, by decide⟩ = e24595 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1522_15) (congrArg (Expr.smartMul e1522) derivative_125_15)).trans (by with_unfolding_all rfl)

theorem derivative_1524_15 : e1524.diff ⟨15, by decide⟩ = e24596 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1516_15) (congrArg (Expr.smartMul e1516) derivative_101_15)).trans (by with_unfolding_all rfl)

theorem derivative_1525_15 : e1525.diff ⟨15, by decide⟩ = e24597 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1512_15) (congrArg (Expr.smartMul e1512) derivative_86_15)).trans (by with_unfolding_all rfl)

theorem derivative_1526_15 : e1526.diff ⟨15, by decide⟩ = e24598 := (congrArg Expr.smartNeg derivative_1525_15).trans (by with_unfolding_all rfl)

theorem derivative_1527_15 : e1527.diff ⟨15, by decide⟩ = e24599 := (congrArg₂ Expr.smartAdd derivative_1524_15 derivative_1526_15).trans (by with_unfolding_all rfl)

theorem derivative_1528_15 : e1528.diff ⟨15, by decide⟩ = e24602 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1527_15) (congrArg (Expr.smartMul e1527) derivative_111_15)).trans (by with_unfolding_all rfl)

theorem derivative_1529_15 : e1529.diff ⟨15, by decide⟩ = e24603 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1512_15) (congrArg (Expr.smartMul e1512) derivative_101_15)).trans (by with_unfolding_all rfl)

theorem derivative_1530_15 : e1530.diff ⟨15, by decide⟩ = e24604 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1516_15) (congrArg (Expr.smartMul e1516) derivative_86_15)).trans (by with_unfolding_all rfl)

theorem derivative_1531_15 : e1531.diff ⟨15, by decide⟩ = e24605 := (congrArg₂ Expr.smartAdd derivative_1529_15 derivative_1530_15).trans (by with_unfolding_all rfl)

theorem derivative_1532_15 : e1532.diff ⟨15, by decide⟩ = e24608 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1531_15) (congrArg (Expr.smartMul e1531) derivative_104_15)).trans (by with_unfolding_all rfl)

theorem derivative_1533_15 : e1533.diff ⟨15, by decide⟩ = e24609 := (congrArg₂ Expr.smartAdd derivative_1532_15 derivative_1532_15).trans (by with_unfolding_all rfl)

theorem derivative_1534_15 : e1534.diff ⟨15, by decide⟩ = e24610 := (congrArg Expr.smartNeg derivative_1533_15).trans (by with_unfolding_all rfl)

theorem derivative_1535_15 : e1535.diff ⟨15, by decide⟩ = e24613 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e307) derivative_1534_15) (congrArg (Expr.smartMul e1534) derivative_307_15)).trans (by with_unfolding_all rfl)

theorem derivative_1536_15 : e1536.diff ⟨15, by decide⟩ = e24614 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1535_15) (congrArg (Expr.smartMul e1535) derivative_101_15)).trans (by with_unfolding_all rfl)

theorem derivative_1537_15 : e1537.diff ⟨15, by decide⟩ = e24615 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1531_15) (congrArg (Expr.smartMul e1531) derivative_86_15)).trans (by with_unfolding_all rfl)

theorem derivative_1538_15 : e1538.diff ⟨15, by decide⟩ = e24616 := (congrArg₂ Expr.smartAdd derivative_1536_15 derivative_1537_15).trans (by with_unfolding_all rfl)

theorem derivative_1539_15 : e1539.diff ⟨15, by decide⟩ = e24619 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1538_15) (congrArg (Expr.smartMul e1538) derivative_115_15)).trans (by with_unfolding_all rfl)

theorem derivative_1540_15 : e1540.diff ⟨15, by decide⟩ = e24620 := (congrArg₂ Expr.smartAdd derivative_1528_15 derivative_1539_15).trans (by with_unfolding_all rfl)

theorem derivative_1541_15 : e1541.diff ⟨15, by decide⟩ = e24623 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e296) derivative_1540_15) (congrArg (Expr.smartMul e1540) derivative_296_15)).trans (by with_unfolding_all rfl)

theorem derivative_1542_15 : e1542.diff ⟨15, by decide⟩ = e24626 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1541_15) (congrArg (Expr.smartMul e1541) derivative_122_15)).trans (by with_unfolding_all rfl)

theorem derivative_1543_15 : e1543.diff ⟨15, by decide⟩ = e24629 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1535_15) (congrArg (Expr.smartMul e1535) derivative_97_15)).trans (by with_unfolding_all rfl)

theorem derivative_1544_15 : e1544.diff ⟨15, by decide⟩ = e24632 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1516_15) (congrArg (Expr.smartMul e1516) derivative_108_15)).trans (by with_unfolding_all rfl)

theorem derivative_1545_15 : e1545.diff ⟨15, by decide⟩ = e24633 := (congrArg₂ Expr.smartAdd derivative_1543_15 derivative_1544_15).trans (by with_unfolding_all rfl)

theorem derivative_1546_15 : e1546.diff ⟨15, by decide⟩ = e24636 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1545_15) (congrArg (Expr.smartMul e1545) derivative_124_15)).trans (by with_unfolding_all rfl)

theorem derivative_1547_15 : e1547.diff ⟨15, by decide⟩ = e24637 := (congrArg₂ Expr.smartAdd derivative_1542_15 derivative_1546_15).trans (by with_unfolding_all rfl)

theorem derivative_1548_15 : e1548.diff ⟨15, by decide⟩ = e24640 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1547_15) (congrArg (Expr.smartMul e1547) derivative_129_15)).trans (by with_unfolding_all rfl)

theorem derivative_1549_15 : e1549.diff ⟨15, by decide⟩ = e24641 := (congrArg₂ Expr.smartAdd derivative_1523_15 derivative_1548_15).trans (by with_unfolding_all rfl)

theorem derivative_1550_15 : e1550.diff ⟨15, by decide⟩ = e24644 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e331) derivative_1538_15) (congrArg (Expr.smartMul e1538) derivative_331_15)).trans (by with_unfolding_all rfl)

theorem derivative_1551_15 : e1551.diff ⟨15, by decide⟩ = e24647 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1550_15) (congrArg (Expr.smartMul e1550) derivative_119_15)).trans (by with_unfolding_all rfl)

theorem derivative_1552_15 : e1552.diff ⟨15, by decide⟩ = e24648 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1531_15) (congrArg (Expr.smartMul e1531) derivative_101_15)).trans (by with_unfolding_all rfl)

theorem derivative_1553_15 : e1553.diff ⟨15, by decide⟩ = e24649 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1535_15) (congrArg (Expr.smartMul e1535) derivative_86_15)).trans (by with_unfolding_all rfl)

theorem derivative_1554_15 : e1554.diff ⟨15, by decide⟩ = e24650 := (congrArg Expr.smartNeg derivative_1553_15).trans (by with_unfolding_all rfl)

theorem derivative_1555_15 : e1555.diff ⟨15, by decide⟩ = e24651 := (congrArg₂ Expr.smartAdd derivative_1552_15 derivative_1554_15).trans (by with_unfolding_all rfl)

theorem derivative_1556_15 : e1556.diff ⟨15, by decide⟩ = e24654 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1555_15) (congrArg (Expr.smartMul e1555) derivative_120_15)).trans (by with_unfolding_all rfl)

theorem derivative_1557_15 : e1557.diff ⟨15, by decide⟩ = e24655 := (congrArg₂ Expr.smartAdd derivative_1551_15 derivative_1556_15).trans (by with_unfolding_all rfl)

theorem derivative_1558_15 : e1558.diff ⟨15, by decide⟩ = e24656 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1557_15) (congrArg (Expr.smartMul e1557) derivative_73_15)).trans (by with_unfolding_all rfl)

theorem derivative_1559_15 : e1559.diff ⟨15, by decide⟩ = e24657 := (congrArg₂ Expr.smartAdd derivative_1549_15 derivative_1558_15).trans (by with_unfolding_all rfl)

theorem derivative_1560_15 : e1560.diff ⟨15, by decide⟩ = e24660 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1557_15) (congrArg (Expr.smartMul e1557) derivative_121_15)).trans (by with_unfolding_all rfl)

theorem derivative_1561_15 : e1561.diff ⟨15, by decide⟩ = e24661 := (congrArg₂ Expr.smartAdd derivative_1560_15 derivative_1560_15).trans (by with_unfolding_all rfl)

theorem derivative_1562_15 : e1562.diff ⟨15, by decide⟩ = e24664 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e351) derivative_1561_15) (congrArg (Expr.smartMul e1561) derivative_351_15)).trans (by with_unfolding_all rfl)

theorem derivative_1563_15 : e1563.diff ⟨15, by decide⟩ = e24667 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e349) derivative_1562_15) (congrArg (Expr.smartMul e1562) derivative_349_15)).trans (by with_unfolding_all rfl)

theorem derivative_1564_15 : e1564.diff ⟨15, by decide⟩ = e24670 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1563_15) (congrArg (Expr.smartMul e1563) derivative_121_15)).trans (by with_unfolding_all rfl)

theorem derivative_1565_15 : e1565.diff ⟨15, by decide⟩ = e24673 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1557_15) (congrArg (Expr.smartMul e1557) derivative_147_15)).trans (by with_unfolding_all rfl)

theorem derivative_1566_15 : e1566.diff ⟨15, by decide⟩ = e24674 := (congrArg₂ Expr.smartAdd derivative_1564_15 derivative_1565_15).trans (by with_unfolding_all rfl)

theorem derivative_1567_15 : e1567.diff ⟨15, by decide⟩ = e24677 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1566_15) (congrArg (Expr.smartMul e1566) derivative_148_15)).trans (by with_unfolding_all rfl)

theorem derivative_1568_15 : e1568.diff ⟨15, by decide⟩ = e24678 := (congrArg₂ Expr.smartAdd derivative_1567_15 derivative_1567_15).trans (by with_unfolding_all rfl)

theorem derivative_1569_15 : e1569.diff ⟨15, by decide⟩ = e24679 := (congrArg Expr.smartNeg derivative_1568_15).trans (by with_unfolding_all rfl)

theorem derivative_1570_15 : e1570.diff ⟨15, by decide⟩ = e24682 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e346) derivative_1569_15) (congrArg (Expr.smartMul e1569) derivative_346_15)).trans (by with_unfolding_all rfl)

theorem derivative_1571_15 : e1571.diff ⟨15, by decide⟩ = e24685 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e344) derivative_1570_15) (congrArg (Expr.smartMul e1570) derivative_344_15)).trans (by with_unfolding_all rfl)

theorem derivative_1572_15 : e1572.diff ⟨15, by decide⟩ = e24688 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1571_15) (congrArg (Expr.smartMul e1571) derivative_183_15)).trans (by with_unfolding_all rfl)

theorem derivative_1573_15 : e1573.diff ⟨15, by decide⟩ = e24689 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1566_15) (congrArg (Expr.smartMul e1566) derivative_67_15)).trans (by with_unfolding_all rfl)

theorem derivative_1574_15 : e1574.diff ⟨15, by decide⟩ = e24692 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1573_15) (congrArg (Expr.smartMul e1573) derivative_184_15)).trans (by with_unfolding_all rfl)

theorem derivative_1575_15 : e1575.diff ⟨15, by decide⟩ = e24693 := (congrArg₂ Expr.smartAdd derivative_1572_15 derivative_1574_15).trans (by with_unfolding_all rfl)

theorem derivative_1576_15 : e1576.diff ⟨15, by decide⟩ = e24694 := (congrArg₂ Expr.smartAdd derivative_1559_15 derivative_1575_15).trans (by with_unfolding_all rfl)

theorem derivative_1577_15 : e1577.diff ⟨15, by decide⟩ = e24697 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1576_15) (congrArg (Expr.smartMul e1576) derivative_182_15)).trans (by with_unfolding_all rfl)

theorem derivative_1578_15 : e1578.diff ⟨15, by decide⟩ = e24698 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1570_15) (congrArg (Expr.smartMul e1570) derivative_158_15)).trans (by with_unfolding_all rfl)

theorem derivative_1579_15 : e1579.diff ⟨15, by decide⟩ = e24699 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1566_15) (congrArg (Expr.smartMul e1566) derivative_143_15)).trans (by with_unfolding_all rfl)

theorem derivative_1580_15 : e1580.diff ⟨15, by decide⟩ = e24700 := (congrArg Expr.smartNeg derivative_1579_15).trans (by with_unfolding_all rfl)

theorem derivative_1581_15 : e1581.diff ⟨15, by decide⟩ = e24701 := (congrArg₂ Expr.smartAdd derivative_1578_15 derivative_1580_15).trans (by with_unfolding_all rfl)

theorem derivative_1582_15 : e1582.diff ⟨15, by decide⟩ = e24704 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1581_15) (congrArg (Expr.smartMul e1581) derivative_168_15)).trans (by with_unfolding_all rfl)

theorem derivative_1583_15 : e1583.diff ⟨15, by decide⟩ = e24705 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1566_15) (congrArg (Expr.smartMul e1566) derivative_158_15)).trans (by with_unfolding_all rfl)

theorem derivative_1584_15 : e1584.diff ⟨15, by decide⟩ = e24706 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1570_15) (congrArg (Expr.smartMul e1570) derivative_143_15)).trans (by with_unfolding_all rfl)

theorem derivative_1585_15 : e1585.diff ⟨15, by decide⟩ = e24707 := (congrArg₂ Expr.smartAdd derivative_1583_15 derivative_1584_15).trans (by with_unfolding_all rfl)

theorem derivative_1586_15 : e1586.diff ⟨15, by decide⟩ = e24710 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1585_15) (congrArg (Expr.smartMul e1585) derivative_161_15)).trans (by with_unfolding_all rfl)

theorem derivative_1587_15 : e1587.diff ⟨15, by decide⟩ = e24711 := (congrArg₂ Expr.smartAdd derivative_1586_15 derivative_1586_15).trans (by with_unfolding_all rfl)

theorem derivative_1588_15 : e1588.diff ⟨15, by decide⟩ = e24712 := (congrArg Expr.smartNeg derivative_1587_15).trans (by with_unfolding_all rfl)

theorem derivative_1589_15 : e1589.diff ⟨15, by decide⟩ = e24715 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e383) derivative_1588_15) (congrArg (Expr.smartMul e1588) derivative_383_15)).trans (by with_unfolding_all rfl)

theorem derivative_1590_15 : e1590.diff ⟨15, by decide⟩ = e24716 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1589_15) (congrArg (Expr.smartMul e1589) derivative_158_15)).trans (by with_unfolding_all rfl)

theorem derivative_1591_15 : e1591.diff ⟨15, by decide⟩ = e24717 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1585_15) (congrArg (Expr.smartMul e1585) derivative_143_15)).trans (by with_unfolding_all rfl)

theorem derivative_1592_15 : e1592.diff ⟨15, by decide⟩ = e24718 := (congrArg₂ Expr.smartAdd derivative_1590_15 derivative_1591_15).trans (by with_unfolding_all rfl)

theorem derivative_1593_15 : e1593.diff ⟨15, by decide⟩ = e24721 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1592_15) (congrArg (Expr.smartMul e1592) derivative_172_15)).trans (by with_unfolding_all rfl)

theorem derivative_1594_15 : e1594.diff ⟨15, by decide⟩ = e24722 := (congrArg₂ Expr.smartAdd derivative_1582_15 derivative_1593_15).trans (by with_unfolding_all rfl)

theorem derivative_1595_15 : e1595.diff ⟨15, by decide⟩ = e24725 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e372) derivative_1594_15) (congrArg (Expr.smartMul e1594) derivative_372_15)).trans (by with_unfolding_all rfl)

theorem derivative_1596_15 : e1596.diff ⟨15, by decide⟩ = e24728 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1595_15) (congrArg (Expr.smartMul e1595) derivative_179_15)).trans (by with_unfolding_all rfl)

theorem derivative_1597_15 : e1597.diff ⟨15, by decide⟩ = e24731 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1589_15) (congrArg (Expr.smartMul e1589) derivative_154_15)).trans (by with_unfolding_all rfl)

theorem derivative_1598_15 : e1598.diff ⟨15, by decide⟩ = e24734 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1570_15) (congrArg (Expr.smartMul e1570) derivative_165_15)).trans (by with_unfolding_all rfl)

theorem derivative_1599_15 : e1599.diff ⟨15, by decide⟩ = e24735 := (congrArg₂ Expr.smartAdd derivative_1597_15 derivative_1598_15).trans (by with_unfolding_all rfl)

theorem derivative_1600_15 : e1600.diff ⟨15, by decide⟩ = e24738 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1599_15) (congrArg (Expr.smartMul e1599) derivative_181_15)).trans (by with_unfolding_all rfl)

theorem derivative_1601_15 : e1601.diff ⟨15, by decide⟩ = e24739 := (congrArg₂ Expr.smartAdd derivative_1596_15 derivative_1600_15).trans (by with_unfolding_all rfl)

theorem derivative_1602_15 : e1602.diff ⟨15, by decide⟩ = e24742 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1601_15) (congrArg (Expr.smartMul e1601) derivative_186_15)).trans (by with_unfolding_all rfl)

theorem derivative_1603_15 : e1603.diff ⟨15, by decide⟩ = e24743 := (congrArg₂ Expr.smartAdd derivative_1577_15 derivative_1602_15).trans (by with_unfolding_all rfl)

theorem derivative_1604_15 : e1604.diff ⟨15, by decide⟩ = e24746 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e407) derivative_1592_15) (congrArg (Expr.smartMul e1592) derivative_407_15)).trans (by with_unfolding_all rfl)

theorem derivative_1605_15 : e1605.diff ⟨15, by decide⟩ = e24749 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1604_15) (congrArg (Expr.smartMul e1604) derivative_176_15)).trans (by with_unfolding_all rfl)

theorem derivative_1606_15 : e1606.diff ⟨15, by decide⟩ = e24750 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1585_15) (congrArg (Expr.smartMul e1585) derivative_158_15)).trans (by with_unfolding_all rfl)

theorem derivative_1607_15 : e1607.diff ⟨15, by decide⟩ = e24751 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1589_15) (congrArg (Expr.smartMul e1589) derivative_143_15)).trans (by with_unfolding_all rfl)

theorem derivative_1608_15 : e1608.diff ⟨15, by decide⟩ = e24752 := (congrArg Expr.smartNeg derivative_1607_15).trans (by with_unfolding_all rfl)

theorem derivative_1609_15 : e1609.diff ⟨15, by decide⟩ = e24753 := (congrArg₂ Expr.smartAdd derivative_1606_15 derivative_1608_15).trans (by with_unfolding_all rfl)

theorem derivative_1610_15 : e1610.diff ⟨15, by decide⟩ = e24756 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1609_15) (congrArg (Expr.smartMul e1609) derivative_177_15)).trans (by with_unfolding_all rfl)

theorem derivative_1611_15 : e1611.diff ⟨15, by decide⟩ = e24757 := (congrArg₂ Expr.smartAdd derivative_1605_15 derivative_1610_15).trans (by with_unfolding_all rfl)

theorem derivative_1612_15 : e1612.diff ⟨15, by decide⟩ = e24758 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1611_15) (congrArg (Expr.smartMul e1611) derivative_188_15)).trans (by with_unfolding_all rfl)

theorem derivative_1613_15 : e1613.diff ⟨15, by decide⟩ = e24759 := (congrArg₂ Expr.smartAdd derivative_1603_15 derivative_1612_15).trans (by with_unfolding_all rfl)

theorem derivative_195_16 : e195.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_5_16).trans (by with_unfolding_all rfl)

theorem derivative_1445_16 : e1445.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e195) derivative_2_16) (congrArg (Expr.smartMul e2) derivative_195_16)).trans (by with_unfolding_all rfl)

theorem derivative_192_16 : e192.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_16) (congrArg (Expr.smartMul e6) derivative_6_16)).trans (by with_unfolding_all rfl)

theorem derivative_193_16 : e193.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e192 e192)))) derivative_192_16).trans (by with_unfolding_all rfl)

theorem derivative_194_16 : e194.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_193_16).trans (by with_unfolding_all rfl)

theorem derivative_1446_16 : e1446.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_1445_16) (congrArg (Expr.smartMul e1445) derivative_194_16)).trans (by with_unfolding_all rfl)

theorem derivative_1447_16 : e1447.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1446_16) (congrArg (Expr.smartMul e1446) derivative_5_16)).trans (by with_unfolding_all rfl)

theorem derivative_1448_16 : e1448.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_16) (congrArg (Expr.smartMul e2) derivative_6_16)).trans (by with_unfolding_all rfl)

theorem derivative_1449_16 : e1449.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1448_16) (congrArg (Expr.smartMul e1448) derivative_7_16)).trans (by with_unfolding_all rfl)

theorem derivative_1450_16 : e1450.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1447_16 derivative_1449_16).trans (by with_unfolding_all rfl)

theorem derivative_1451_16 : e1451.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1450_16) (congrArg (Expr.smartMul e1450) derivative_10_16)).trans (by with_unfolding_all rfl)

theorem derivative_1452_16 : e1452.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1450_16) (congrArg (Expr.smartMul e1450) derivative_8_16)).trans (by with_unfolding_all rfl)

theorem derivative_1453_16 : e1453.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1452_16 derivative_1452_16).trans (by with_unfolding_all rfl)

theorem derivative_204_16 : e204.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_16) (congrArg (Expr.smartMul e30) derivative_13_16)).trans (by with_unfolding_all rfl)

theorem derivative_205_16 : e205.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e204 e204)))) derivative_204_16).trans (by with_unfolding_all rfl)

theorem derivative_1454_16 : e1454.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e205) derivative_1453_16) (congrArg (Expr.smartMul e1453) derivative_205_16)).trans (by with_unfolding_all rfl)

theorem derivative_201_16 : e201.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_16) (congrArg (Expr.smartMul e30) derivative_30_16)).trans (by with_unfolding_all rfl)

theorem derivative_202_16 : e202.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e201 e201)))) derivative_201_16).trans (by with_unfolding_all rfl)

theorem derivative_203_16 : e203.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_202_16).trans (by with_unfolding_all rfl)

theorem derivative_1455_16 : e1455.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e203) derivative_1454_16) (congrArg (Expr.smartMul e1454) derivative_203_16)).trans (by with_unfolding_all rfl)

theorem derivative_1456_16 : e1456.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1455_16) (congrArg (Expr.smartMul e1455) derivative_8_16)).trans (by with_unfolding_all rfl)

theorem derivative_1457_16 : e1457.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1450_16) (congrArg (Expr.smartMul e1450) derivative_31_16)).trans (by with_unfolding_all rfl)

theorem derivative_1458_16 : e1458.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1456_16 derivative_1457_16).trans (by with_unfolding_all rfl)

theorem derivative_1459_16 : e1459.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1458_16) (congrArg (Expr.smartMul e1458) derivative_32_16)).trans (by with_unfolding_all rfl)

theorem derivative_1460_16 : e1460.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1459_16 derivative_1459_16).trans (by with_unfolding_all rfl)

theorem derivative_1461_16 : e1461.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1460_16).trans (by with_unfolding_all rfl)

theorem derivative_1462_16 : e1462.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e200) derivative_1461_16) (congrArg (Expr.smartMul e1461) derivative_200_16)).trans (by with_unfolding_all rfl)

theorem derivative_1463_16 : e1463.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e198) derivative_1462_16) (congrArg (Expr.smartMul e1462) derivative_198_16)).trans (by with_unfolding_all rfl)

theorem derivative_1464_16 : e1464.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1463_16) (congrArg (Expr.smartMul e1463) derivative_68_16)).trans (by with_unfolding_all rfl)

theorem derivative_1465_16 : e1465.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1458_16) (congrArg (Expr.smartMul e1458) derivative_67_16)).trans (by with_unfolding_all rfl)

theorem derivative_1466_16 : e1466.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1465_16) (congrArg (Expr.smartMul e1465) derivative_69_16)).trans (by with_unfolding_all rfl)

theorem derivative_1467_16 : e1467.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1464_16 derivative_1466_16).trans (by with_unfolding_all rfl)

theorem derivative_1468_16 : e1468.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1451_16 derivative_1467_16).trans (by with_unfolding_all rfl)

theorem derivative_1469_16 : e1469.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1468_16) (congrArg (Expr.smartMul e1468) derivative_66_16)).trans (by with_unfolding_all rfl)

theorem derivative_1470_16 : e1470.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1462_16) (congrArg (Expr.smartMul e1462) derivative_42_16)).trans (by with_unfolding_all rfl)

theorem derivative_1471_16 : e1471.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1458_16) (congrArg (Expr.smartMul e1458) derivative_26_16)).trans (by with_unfolding_all rfl)

theorem derivative_1472_16 : e1472.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1471_16).trans (by with_unfolding_all rfl)

theorem derivative_1473_16 : e1473.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1470_16 derivative_1472_16).trans (by with_unfolding_all rfl)

theorem derivative_1474_16 : e1474.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1473_16) (congrArg (Expr.smartMul e1473) derivative_52_16)).trans (by with_unfolding_all rfl)

theorem derivative_1475_16 : e1475.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1458_16) (congrArg (Expr.smartMul e1458) derivative_42_16)).trans (by with_unfolding_all rfl)

theorem derivative_1476_16 : e1476.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1462_16) (congrArg (Expr.smartMul e1462) derivative_26_16)).trans (by with_unfolding_all rfl)

theorem derivative_1477_16 : e1477.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1475_16 derivative_1476_16).trans (by with_unfolding_all rfl)

theorem derivative_1478_16 : e1478.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1477_16) (congrArg (Expr.smartMul e1477) derivative_45_16)).trans (by with_unfolding_all rfl)

theorem derivative_1479_16 : e1479.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1478_16 derivative_1478_16).trans (by with_unfolding_all rfl)

theorem derivative_1480_16 : e1480.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1479_16).trans (by with_unfolding_all rfl)

theorem derivative_1481_16 : e1481.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1480_16) (congrArg (Expr.smartMul e1480) derivative_227_16)).trans (by with_unfolding_all rfl)

theorem derivative_1482_16 : e1482.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1481_16) (congrArg (Expr.smartMul e1481) derivative_42_16)).trans (by with_unfolding_all rfl)

theorem derivative_1483_16 : e1483.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1477_16) (congrArg (Expr.smartMul e1477) derivative_26_16)).trans (by with_unfolding_all rfl)

theorem derivative_1484_16 : e1484.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1482_16 derivative_1483_16).trans (by with_unfolding_all rfl)

theorem derivative_1485_16 : e1485.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1484_16) (congrArg (Expr.smartMul e1484) derivative_56_16)).trans (by with_unfolding_all rfl)

theorem derivative_1486_16 : e1486.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1474_16 derivative_1485_16).trans (by with_unfolding_all rfl)

theorem derivative_1487_16 : e1487.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e208) derivative_1486_16) (congrArg (Expr.smartMul e1486) derivative_208_16)).trans (by with_unfolding_all rfl)

theorem derivative_1488_16 : e1488.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1487_16) (congrArg (Expr.smartMul e1487) derivative_63_16)).trans (by with_unfolding_all rfl)

theorem derivative_1489_16 : e1489.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1481_16) (congrArg (Expr.smartMul e1481) derivative_38_16)).trans (by with_unfolding_all rfl)

theorem derivative_1490_16 : e1490.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1462_16) (congrArg (Expr.smartMul e1462) derivative_49_16)).trans (by with_unfolding_all rfl)

theorem derivative_1491_16 : e1491.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1489_16 derivative_1490_16).trans (by with_unfolding_all rfl)

theorem derivative_1492_16 : e1492.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1491_16) (congrArg (Expr.smartMul e1491) derivative_65_16)).trans (by with_unfolding_all rfl)

theorem derivative_1493_16 : e1493.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1488_16 derivative_1492_16).trans (by with_unfolding_all rfl)

theorem derivative_1494_16 : e1494.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1493_16) (congrArg (Expr.smartMul e1493) derivative_71_16)).trans (by with_unfolding_all rfl)

theorem derivative_1495_16 : e1495.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1469_16 derivative_1494_16).trans (by with_unfolding_all rfl)

theorem derivative_1496_16 : e1496.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1484_16) (congrArg (Expr.smartMul e1484) derivative_251_16)).trans (by with_unfolding_all rfl)

theorem derivative_1497_16 : e1497.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1496_16) (congrArg (Expr.smartMul e1496) derivative_60_16)).trans (by with_unfolding_all rfl)

theorem derivative_1498_16 : e1498.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1477_16) (congrArg (Expr.smartMul e1477) derivative_42_16)).trans (by with_unfolding_all rfl)

theorem derivative_1499_16 : e1499.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1481_16) (congrArg (Expr.smartMul e1481) derivative_26_16)).trans (by with_unfolding_all rfl)

theorem derivative_1500_16 : e1500.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1499_16).trans (by with_unfolding_all rfl)

theorem derivative_1501_16 : e1501.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1498_16 derivative_1500_16).trans (by with_unfolding_all rfl)

theorem derivative_1502_16 : e1502.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1501_16) (congrArg (Expr.smartMul e1501) derivative_61_16)).trans (by with_unfolding_all rfl)

theorem derivative_1503_16 : e1503.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1497_16 derivative_1502_16).trans (by with_unfolding_all rfl)

theorem derivative_1504_16 : e1504.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1503_16) (congrArg (Expr.smartMul e1503) derivative_73_16)).trans (by with_unfolding_all rfl)

theorem derivative_1505_16 : e1505.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1495_16 derivative_1504_16).trans (by with_unfolding_all rfl)

theorem derivative_1506_16 : e1506.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1503_16) (congrArg (Expr.smartMul e1503) derivative_62_16)).trans (by with_unfolding_all rfl)

theorem derivative_1507_16 : e1507.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1506_16 derivative_1506_16).trans (by with_unfolding_all rfl)

theorem derivative_1508_16 : e1508.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e275) derivative_1507_16) (congrArg (Expr.smartMul e1507) derivative_275_16)).trans (by with_unfolding_all rfl)

theorem derivative_1509_16 : e1509.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e273) derivative_1508_16) (congrArg (Expr.smartMul e1508) derivative_273_16)).trans (by with_unfolding_all rfl)

theorem derivative_1510_16 : e1510.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1509_16) (congrArg (Expr.smartMul e1509) derivative_62_16)).trans (by with_unfolding_all rfl)

theorem derivative_1511_16 : e1511.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1503_16) (congrArg (Expr.smartMul e1503) derivative_90_16)).trans (by with_unfolding_all rfl)

theorem derivative_1512_16 : e1512.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1510_16 derivative_1511_16).trans (by with_unfolding_all rfl)

theorem derivative_1513_16 : e1513.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1512_16) (congrArg (Expr.smartMul e1512) derivative_91_16)).trans (by with_unfolding_all rfl)

theorem derivative_1514_16 : e1514.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1513_16 derivative_1513_16).trans (by with_unfolding_all rfl)

theorem derivative_1515_16 : e1515.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1514_16).trans (by with_unfolding_all rfl)

theorem derivative_1516_16 : e1516.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e270) derivative_1515_16) (congrArg (Expr.smartMul e1515) derivative_270_16)).trans (by with_unfolding_all rfl)

theorem derivative_1517_16 : e1517.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e268) derivative_1516_16) (congrArg (Expr.smartMul e1516) derivative_268_16)).trans (by with_unfolding_all rfl)

theorem derivative_1518_16 : e1518.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1517_16) (congrArg (Expr.smartMul e1517) derivative_126_16)).trans (by with_unfolding_all rfl)

theorem derivative_1519_16 : e1519.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1512_16) (congrArg (Expr.smartMul e1512) derivative_67_16)).trans (by with_unfolding_all rfl)

theorem derivative_1520_16 : e1520.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1519_16) (congrArg (Expr.smartMul e1519) derivative_127_16)).trans (by with_unfolding_all rfl)

theorem derivative_1521_16 : e1521.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1518_16 derivative_1520_16).trans (by with_unfolding_all rfl)

theorem derivative_1522_16 : e1522.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1505_16 derivative_1521_16).trans (by with_unfolding_all rfl)

theorem derivative_1523_16 : e1523.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1522_16) (congrArg (Expr.smartMul e1522) derivative_125_16)).trans (by with_unfolding_all rfl)

theorem derivative_1524_16 : e1524.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1516_16) (congrArg (Expr.smartMul e1516) derivative_101_16)).trans (by with_unfolding_all rfl)

theorem derivative_1525_16 : e1525.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1512_16) (congrArg (Expr.smartMul e1512) derivative_86_16)).trans (by with_unfolding_all rfl)

theorem derivative_1526_16 : e1526.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1525_16).trans (by with_unfolding_all rfl)

theorem derivative_1527_16 : e1527.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1524_16 derivative_1526_16).trans (by with_unfolding_all rfl)

theorem derivative_1528_16 : e1528.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1527_16) (congrArg (Expr.smartMul e1527) derivative_111_16)).trans (by with_unfolding_all rfl)

theorem derivative_1529_16 : e1529.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1512_16) (congrArg (Expr.smartMul e1512) derivative_101_16)).trans (by with_unfolding_all rfl)

theorem derivative_1530_16 : e1530.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1516_16) (congrArg (Expr.smartMul e1516) derivative_86_16)).trans (by with_unfolding_all rfl)

theorem derivative_1531_16 : e1531.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1529_16 derivative_1530_16).trans (by with_unfolding_all rfl)

theorem derivative_1532_16 : e1532.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1531_16) (congrArg (Expr.smartMul e1531) derivative_104_16)).trans (by with_unfolding_all rfl)

theorem derivative_1533_16 : e1533.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1532_16 derivative_1532_16).trans (by with_unfolding_all rfl)

theorem derivative_1534_16 : e1534.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1533_16).trans (by with_unfolding_all rfl)

theorem derivative_1535_16 : e1535.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e307) derivative_1534_16) (congrArg (Expr.smartMul e1534) derivative_307_16)).trans (by with_unfolding_all rfl)

theorem derivative_1536_16 : e1536.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1535_16) (congrArg (Expr.smartMul e1535) derivative_101_16)).trans (by with_unfolding_all rfl)

theorem derivative_1537_16 : e1537.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1531_16) (congrArg (Expr.smartMul e1531) derivative_86_16)).trans (by with_unfolding_all rfl)

theorem derivative_1538_16 : e1538.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1536_16 derivative_1537_16).trans (by with_unfolding_all rfl)

theorem derivative_1539_16 : e1539.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1538_16) (congrArg (Expr.smartMul e1538) derivative_115_16)).trans (by with_unfolding_all rfl)

theorem derivative_1540_16 : e1540.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1528_16 derivative_1539_16).trans (by with_unfolding_all rfl)

theorem derivative_1541_16 : e1541.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e296) derivative_1540_16) (congrArg (Expr.smartMul e1540) derivative_296_16)).trans (by with_unfolding_all rfl)

theorem derivative_1542_16 : e1542.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1541_16) (congrArg (Expr.smartMul e1541) derivative_122_16)).trans (by with_unfolding_all rfl)

theorem derivative_1543_16 : e1543.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1535_16) (congrArg (Expr.smartMul e1535) derivative_97_16)).trans (by with_unfolding_all rfl)

theorem derivative_1544_16 : e1544.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1516_16) (congrArg (Expr.smartMul e1516) derivative_108_16)).trans (by with_unfolding_all rfl)

theorem derivative_1545_16 : e1545.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1543_16 derivative_1544_16).trans (by with_unfolding_all rfl)

theorem derivative_1546_16 : e1546.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1545_16) (congrArg (Expr.smartMul e1545) derivative_124_16)).trans (by with_unfolding_all rfl)

theorem derivative_1547_16 : e1547.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1542_16 derivative_1546_16).trans (by with_unfolding_all rfl)

theorem derivative_1548_16 : e1548.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1547_16) (congrArg (Expr.smartMul e1547) derivative_129_16)).trans (by with_unfolding_all rfl)

theorem derivative_1549_16 : e1549.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1523_16 derivative_1548_16).trans (by with_unfolding_all rfl)

theorem derivative_1550_16 : e1550.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e331) derivative_1538_16) (congrArg (Expr.smartMul e1538) derivative_331_16)).trans (by with_unfolding_all rfl)

theorem derivative_1551_16 : e1551.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1550_16) (congrArg (Expr.smartMul e1550) derivative_119_16)).trans (by with_unfolding_all rfl)

theorem derivative_1552_16 : e1552.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1531_16) (congrArg (Expr.smartMul e1531) derivative_101_16)).trans (by with_unfolding_all rfl)

theorem derivative_1553_16 : e1553.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1535_16) (congrArg (Expr.smartMul e1535) derivative_86_16)).trans (by with_unfolding_all rfl)

theorem derivative_1554_16 : e1554.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1553_16).trans (by with_unfolding_all rfl)

theorem derivative_1555_16 : e1555.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1552_16 derivative_1554_16).trans (by with_unfolding_all rfl)

theorem derivative_1556_16 : e1556.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1555_16) (congrArg (Expr.smartMul e1555) derivative_120_16)).trans (by with_unfolding_all rfl)

theorem derivative_1557_16 : e1557.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1551_16 derivative_1556_16).trans (by with_unfolding_all rfl)

theorem derivative_1558_16 : e1558.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1557_16) (congrArg (Expr.smartMul e1557) derivative_73_16)).trans (by with_unfolding_all rfl)

theorem derivative_1559_16 : e1559.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1549_16 derivative_1558_16).trans (by with_unfolding_all rfl)

theorem derivative_1560_16 : e1560.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1557_16) (congrArg (Expr.smartMul e1557) derivative_121_16)).trans (by with_unfolding_all rfl)

theorem derivative_1561_16 : e1561.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1560_16 derivative_1560_16).trans (by with_unfolding_all rfl)

theorem derivative_1562_16 : e1562.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e351) derivative_1561_16) (congrArg (Expr.smartMul e1561) derivative_351_16)).trans (by with_unfolding_all rfl)

theorem derivative_1563_16 : e1563.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e349) derivative_1562_16) (congrArg (Expr.smartMul e1562) derivative_349_16)).trans (by with_unfolding_all rfl)

theorem derivative_1564_16 : e1564.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1563_16) (congrArg (Expr.smartMul e1563) derivative_121_16)).trans (by with_unfolding_all rfl)

theorem derivative_1565_16 : e1565.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1557_16) (congrArg (Expr.smartMul e1557) derivative_147_16)).trans (by with_unfolding_all rfl)

theorem derivative_1566_16 : e1566.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1564_16 derivative_1565_16).trans (by with_unfolding_all rfl)

theorem derivative_1567_16 : e1567.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1566_16) (congrArg (Expr.smartMul e1566) derivative_148_16)).trans (by with_unfolding_all rfl)

theorem derivative_1568_16 : e1568.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1567_16 derivative_1567_16).trans (by with_unfolding_all rfl)

theorem derivative_1569_16 : e1569.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1568_16).trans (by with_unfolding_all rfl)

theorem derivative_1570_16 : e1570.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e346) derivative_1569_16) (congrArg (Expr.smartMul e1569) derivative_346_16)).trans (by with_unfolding_all rfl)

theorem derivative_1571_16 : e1571.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e344) derivative_1570_16) (congrArg (Expr.smartMul e1570) derivative_344_16)).trans (by with_unfolding_all rfl)

theorem derivative_1572_16 : e1572.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1571_16) (congrArg (Expr.smartMul e1571) derivative_183_16)).trans (by with_unfolding_all rfl)

theorem derivative_1573_16 : e1573.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1566_16) (congrArg (Expr.smartMul e1566) derivative_67_16)).trans (by with_unfolding_all rfl)

theorem derivative_1574_16 : e1574.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1573_16) (congrArg (Expr.smartMul e1573) derivative_184_16)).trans (by with_unfolding_all rfl)

theorem derivative_1575_16 : e1575.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1572_16 derivative_1574_16).trans (by with_unfolding_all rfl)

theorem derivative_1576_16 : e1576.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1559_16 derivative_1575_16).trans (by with_unfolding_all rfl)

theorem derivative_1577_16 : e1577.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1576_16) (congrArg (Expr.smartMul e1576) derivative_182_16)).trans (by with_unfolding_all rfl)

theorem derivative_1578_16 : e1578.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1570_16) (congrArg (Expr.smartMul e1570) derivative_158_16)).trans (by with_unfolding_all rfl)

theorem derivative_1579_16 : e1579.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1566_16) (congrArg (Expr.smartMul e1566) derivative_143_16)).trans (by with_unfolding_all rfl)

theorem derivative_1580_16 : e1580.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1579_16).trans (by with_unfolding_all rfl)

theorem derivative_1581_16 : e1581.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1578_16 derivative_1580_16).trans (by with_unfolding_all rfl)

theorem derivative_1582_16 : e1582.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1581_16) (congrArg (Expr.smartMul e1581) derivative_168_16)).trans (by with_unfolding_all rfl)

theorem derivative_1583_16 : e1583.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1566_16) (congrArg (Expr.smartMul e1566) derivative_158_16)).trans (by with_unfolding_all rfl)

theorem derivative_1584_16 : e1584.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1570_16) (congrArg (Expr.smartMul e1570) derivative_143_16)).trans (by with_unfolding_all rfl)

theorem derivative_1585_16 : e1585.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1583_16 derivative_1584_16).trans (by with_unfolding_all rfl)

theorem derivative_1586_16 : e1586.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1585_16) (congrArg (Expr.smartMul e1585) derivative_161_16)).trans (by with_unfolding_all rfl)

theorem derivative_1587_16 : e1587.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1586_16 derivative_1586_16).trans (by with_unfolding_all rfl)

theorem derivative_1588_16 : e1588.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1587_16).trans (by with_unfolding_all rfl)

theorem derivative_1589_16 : e1589.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e383) derivative_1588_16) (congrArg (Expr.smartMul e1588) derivative_383_16)).trans (by with_unfolding_all rfl)

theorem derivative_1590_16 : e1590.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1589_16) (congrArg (Expr.smartMul e1589) derivative_158_16)).trans (by with_unfolding_all rfl)

theorem derivative_1591_16 : e1591.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1585_16) (congrArg (Expr.smartMul e1585) derivative_143_16)).trans (by with_unfolding_all rfl)

theorem derivative_1592_16 : e1592.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1590_16 derivative_1591_16).trans (by with_unfolding_all rfl)

theorem derivative_1593_16 : e1593.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1592_16) (congrArg (Expr.smartMul e1592) derivative_172_16)).trans (by with_unfolding_all rfl)

theorem derivative_1594_16 : e1594.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1582_16 derivative_1593_16).trans (by with_unfolding_all rfl)

theorem derivative_1595_16 : e1595.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e372) derivative_1594_16) (congrArg (Expr.smartMul e1594) derivative_372_16)).trans (by with_unfolding_all rfl)

theorem derivative_1596_16 : e1596.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1595_16) (congrArg (Expr.smartMul e1595) derivative_179_16)).trans (by with_unfolding_all rfl)

theorem derivative_1597_16 : e1597.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1589_16) (congrArg (Expr.smartMul e1589) derivative_154_16)).trans (by with_unfolding_all rfl)

theorem derivative_1598_16 : e1598.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1570_16) (congrArg (Expr.smartMul e1570) derivative_165_16)).trans (by with_unfolding_all rfl)

theorem derivative_1599_16 : e1599.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1597_16 derivative_1598_16).trans (by with_unfolding_all rfl)

theorem derivative_1600_16 : e1600.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1599_16) (congrArg (Expr.smartMul e1599) derivative_181_16)).trans (by with_unfolding_all rfl)

theorem derivative_1601_16 : e1601.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1596_16 derivative_1600_16).trans (by with_unfolding_all rfl)

theorem derivative_1602_16 : e1602.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1601_16) (congrArg (Expr.smartMul e1601) derivative_186_16)).trans (by with_unfolding_all rfl)

theorem derivative_1603_16 : e1603.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1577_16 derivative_1602_16).trans (by with_unfolding_all rfl)

theorem derivative_1604_16 : e1604.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e407) derivative_1592_16) (congrArg (Expr.smartMul e1592) derivative_407_16)).trans (by with_unfolding_all rfl)

theorem derivative_1605_16 : e1605.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1604_16) (congrArg (Expr.smartMul e1604) derivative_176_16)).trans (by with_unfolding_all rfl)

theorem derivative_1606_16 : e1606.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1585_16) (congrArg (Expr.smartMul e1585) derivative_158_16)).trans (by with_unfolding_all rfl)

theorem derivative_1607_16 : e1607.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1589_16) (congrArg (Expr.smartMul e1589) derivative_143_16)).trans (by with_unfolding_all rfl)

theorem derivative_1608_16 : e1608.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1607_16).trans (by with_unfolding_all rfl)

theorem derivative_1609_16 : e1609.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1606_16 derivative_1608_16).trans (by with_unfolding_all rfl)

theorem derivative_1610_16 : e1610.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1609_16) (congrArg (Expr.smartMul e1609) derivative_177_16)).trans (by with_unfolding_all rfl)

theorem derivative_1611_16 : e1611.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1605_16 derivative_1610_16).trans (by with_unfolding_all rfl)

theorem derivative_1612_16 : e1612.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1611_16) (congrArg (Expr.smartMul e1611) derivative_188_16)).trans (by with_unfolding_all rfl)

theorem derivative_1613_16 : e1613.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1603_16 derivative_1612_16).trans (by with_unfolding_all rfl)

theorem derivative_195_17 : e195.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_5_17).trans (by with_unfolding_all rfl)

theorem derivative_1445_17 : e1445.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e195) derivative_2_17) (congrArg (Expr.smartMul e2) derivative_195_17)).trans (by with_unfolding_all rfl)

theorem derivative_192_17 : e192.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_17) (congrArg (Expr.smartMul e6) derivative_6_17)).trans (by with_unfolding_all rfl)

theorem derivative_193_17 : e193.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e192 e192)))) derivative_192_17).trans (by with_unfolding_all rfl)

theorem derivative_194_17 : e194.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_193_17).trans (by with_unfolding_all rfl)

theorem derivative_1446_17 : e1446.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_1445_17) (congrArg (Expr.smartMul e1445) derivative_194_17)).trans (by with_unfolding_all rfl)

theorem derivative_1447_17 : e1447.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1446_17) (congrArg (Expr.smartMul e1446) derivative_5_17)).trans (by with_unfolding_all rfl)

theorem derivative_1448_17 : e1448.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_17) (congrArg (Expr.smartMul e2) derivative_6_17)).trans (by with_unfolding_all rfl)

theorem derivative_1449_17 : e1449.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1448_17) (congrArg (Expr.smartMul e1448) derivative_7_17)).trans (by with_unfolding_all rfl)

theorem derivative_1450_17 : e1450.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1447_17 derivative_1449_17).trans (by with_unfolding_all rfl)

theorem derivative_1451_17 : e1451.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1450_17) (congrArg (Expr.smartMul e1450) derivative_10_17)).trans (by with_unfolding_all rfl)

theorem derivative_1452_17 : e1452.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1450_17) (congrArg (Expr.smartMul e1450) derivative_8_17)).trans (by with_unfolding_all rfl)

theorem derivative_1453_17 : e1453.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1452_17 derivative_1452_17).trans (by with_unfolding_all rfl)

theorem derivative_204_17 : e204.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_17) (congrArg (Expr.smartMul e30) derivative_13_17)).trans (by with_unfolding_all rfl)

theorem derivative_205_17 : e205.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e204 e204)))) derivative_204_17).trans (by with_unfolding_all rfl)

theorem derivative_1454_17 : e1454.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e205) derivative_1453_17) (congrArg (Expr.smartMul e1453) derivative_205_17)).trans (by with_unfolding_all rfl)

theorem derivative_201_17 : e201.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_17) (congrArg (Expr.smartMul e30) derivative_30_17)).trans (by with_unfolding_all rfl)

theorem derivative_202_17 : e202.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e201 e201)))) derivative_201_17).trans (by with_unfolding_all rfl)

theorem derivative_203_17 : e203.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_202_17).trans (by with_unfolding_all rfl)

theorem derivative_1455_17 : e1455.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e203) derivative_1454_17) (congrArg (Expr.smartMul e1454) derivative_203_17)).trans (by with_unfolding_all rfl)

theorem derivative_1456_17 : e1456.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1455_17) (congrArg (Expr.smartMul e1455) derivative_8_17)).trans (by with_unfolding_all rfl)

theorem derivative_1457_17 : e1457.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1450_17) (congrArg (Expr.smartMul e1450) derivative_31_17)).trans (by with_unfolding_all rfl)

theorem derivative_1458_17 : e1458.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1456_17 derivative_1457_17).trans (by with_unfolding_all rfl)

theorem derivative_1459_17 : e1459.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1458_17) (congrArg (Expr.smartMul e1458) derivative_32_17)).trans (by with_unfolding_all rfl)

theorem derivative_1460_17 : e1460.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1459_17 derivative_1459_17).trans (by with_unfolding_all rfl)

theorem derivative_1461_17 : e1461.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1460_17).trans (by with_unfolding_all rfl)

theorem derivative_1462_17 : e1462.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e200) derivative_1461_17) (congrArg (Expr.smartMul e1461) derivative_200_17)).trans (by with_unfolding_all rfl)

theorem derivative_1463_17 : e1463.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e198) derivative_1462_17) (congrArg (Expr.smartMul e1462) derivative_198_17)).trans (by with_unfolding_all rfl)

theorem derivative_1464_17 : e1464.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1463_17) (congrArg (Expr.smartMul e1463) derivative_68_17)).trans (by with_unfolding_all rfl)

theorem derivative_1465_17 : e1465.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1458_17) (congrArg (Expr.smartMul e1458) derivative_67_17)).trans (by with_unfolding_all rfl)

theorem derivative_1466_17 : e1466.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1465_17) (congrArg (Expr.smartMul e1465) derivative_69_17)).trans (by with_unfolding_all rfl)

theorem derivative_1467_17 : e1467.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1464_17 derivative_1466_17).trans (by with_unfolding_all rfl)

theorem derivative_1468_17 : e1468.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1451_17 derivative_1467_17).trans (by with_unfolding_all rfl)

theorem derivative_1469_17 : e1469.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1468_17) (congrArg (Expr.smartMul e1468) derivative_66_17)).trans (by with_unfolding_all rfl)

theorem derivative_1470_17 : e1470.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1462_17) (congrArg (Expr.smartMul e1462) derivative_42_17)).trans (by with_unfolding_all rfl)

theorem derivative_1471_17 : e1471.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1458_17) (congrArg (Expr.smartMul e1458) derivative_26_17)).trans (by with_unfolding_all rfl)

theorem derivative_1472_17 : e1472.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1471_17).trans (by with_unfolding_all rfl)

theorem derivative_1473_17 : e1473.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1470_17 derivative_1472_17).trans (by with_unfolding_all rfl)

theorem derivative_1474_17 : e1474.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1473_17) (congrArg (Expr.smartMul e1473) derivative_52_17)).trans (by with_unfolding_all rfl)

theorem derivative_1475_17 : e1475.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1458_17) (congrArg (Expr.smartMul e1458) derivative_42_17)).trans (by with_unfolding_all rfl)

theorem derivative_1476_17 : e1476.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1462_17) (congrArg (Expr.smartMul e1462) derivative_26_17)).trans (by with_unfolding_all rfl)

theorem derivative_1477_17 : e1477.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1475_17 derivative_1476_17).trans (by with_unfolding_all rfl)

theorem derivative_1478_17 : e1478.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1477_17) (congrArg (Expr.smartMul e1477) derivative_45_17)).trans (by with_unfolding_all rfl)

theorem derivative_1479_17 : e1479.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1478_17 derivative_1478_17).trans (by with_unfolding_all rfl)

theorem derivative_1480_17 : e1480.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1479_17).trans (by with_unfolding_all rfl)

theorem derivative_1481_17 : e1481.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e227) derivative_1480_17) (congrArg (Expr.smartMul e1480) derivative_227_17)).trans (by with_unfolding_all rfl)

theorem derivative_1482_17 : e1482.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1481_17) (congrArg (Expr.smartMul e1481) derivative_42_17)).trans (by with_unfolding_all rfl)

theorem derivative_1483_17 : e1483.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1477_17) (congrArg (Expr.smartMul e1477) derivative_26_17)).trans (by with_unfolding_all rfl)

theorem derivative_1484_17 : e1484.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1482_17 derivative_1483_17).trans (by with_unfolding_all rfl)

theorem derivative_1485_17 : e1485.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1484_17) (congrArg (Expr.smartMul e1484) derivative_56_17)).trans (by with_unfolding_all rfl)

theorem derivative_1486_17 : e1486.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1474_17 derivative_1485_17).trans (by with_unfolding_all rfl)

theorem derivative_1487_17 : e1487.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e208) derivative_1486_17) (congrArg (Expr.smartMul e1486) derivative_208_17)).trans (by with_unfolding_all rfl)

theorem derivative_1488_17 : e1488.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1487_17) (congrArg (Expr.smartMul e1487) derivative_63_17)).trans (by with_unfolding_all rfl)

theorem derivative_1489_17 : e1489.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1481_17) (congrArg (Expr.smartMul e1481) derivative_38_17)).trans (by with_unfolding_all rfl)

theorem derivative_1490_17 : e1490.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1462_17) (congrArg (Expr.smartMul e1462) derivative_49_17)).trans (by with_unfolding_all rfl)

theorem derivative_1491_17 : e1491.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1489_17 derivative_1490_17).trans (by with_unfolding_all rfl)

theorem derivative_1492_17 : e1492.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1491_17) (congrArg (Expr.smartMul e1491) derivative_65_17)).trans (by with_unfolding_all rfl)

theorem derivative_1493_17 : e1493.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1488_17 derivative_1492_17).trans (by with_unfolding_all rfl)

theorem derivative_1494_17 : e1494.diff ⟨17, by decide⟩ = e1493 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1493_17) (congrArg (Expr.smartMul e1493) derivative_71_17)).trans (by with_unfolding_all rfl)

theorem derivative_1495_17 : e1495.diff ⟨17, by decide⟩ = e1493 := (congrArg₂ Expr.smartAdd derivative_1469_17 derivative_1494_17).trans (by with_unfolding_all rfl)

theorem derivative_1496_17 : e1496.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1484_17) (congrArg (Expr.smartMul e1484) derivative_251_17)).trans (by with_unfolding_all rfl)

theorem derivative_1497_17 : e1497.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1496_17) (congrArg (Expr.smartMul e1496) derivative_60_17)).trans (by with_unfolding_all rfl)

theorem derivative_1498_17 : e1498.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1477_17) (congrArg (Expr.smartMul e1477) derivative_42_17)).trans (by with_unfolding_all rfl)

theorem derivative_1499_17 : e1499.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1481_17) (congrArg (Expr.smartMul e1481) derivative_26_17)).trans (by with_unfolding_all rfl)

theorem derivative_1500_17 : e1500.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1499_17).trans (by with_unfolding_all rfl)

theorem derivative_1501_17 : e1501.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1498_17 derivative_1500_17).trans (by with_unfolding_all rfl)

theorem derivative_1502_17 : e1502.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1501_17) (congrArg (Expr.smartMul e1501) derivative_61_17)).trans (by with_unfolding_all rfl)

theorem derivative_1503_17 : e1503.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1497_17 derivative_1502_17).trans (by with_unfolding_all rfl)

theorem derivative_1504_17 : e1504.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1503_17) (congrArg (Expr.smartMul e1503) derivative_73_17)).trans (by with_unfolding_all rfl)

theorem derivative_1505_17 : e1505.diff ⟨17, by decide⟩ = e1493 := (congrArg₂ Expr.smartAdd derivative_1495_17 derivative_1504_17).trans (by with_unfolding_all rfl)

theorem derivative_1506_17 : e1506.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1503_17) (congrArg (Expr.smartMul e1503) derivative_62_17)).trans (by with_unfolding_all rfl)

theorem derivative_1507_17 : e1507.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1506_17 derivative_1506_17).trans (by with_unfolding_all rfl)

theorem derivative_1508_17 : e1508.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e275) derivative_1507_17) (congrArg (Expr.smartMul e1507) derivative_275_17)).trans (by with_unfolding_all rfl)

theorem derivative_1509_17 : e1509.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e273) derivative_1508_17) (congrArg (Expr.smartMul e1508) derivative_273_17)).trans (by with_unfolding_all rfl)

theorem derivative_1510_17 : e1510.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1509_17) (congrArg (Expr.smartMul e1509) derivative_62_17)).trans (by with_unfolding_all rfl)

theorem derivative_1511_17 : e1511.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1503_17) (congrArg (Expr.smartMul e1503) derivative_90_17)).trans (by with_unfolding_all rfl)

theorem derivative_1512_17 : e1512.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1510_17 derivative_1511_17).trans (by with_unfolding_all rfl)

theorem derivative_1513_17 : e1513.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1512_17) (congrArg (Expr.smartMul e1512) derivative_91_17)).trans (by with_unfolding_all rfl)

theorem derivative_1514_17 : e1514.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1513_17 derivative_1513_17).trans (by with_unfolding_all rfl)

theorem derivative_1515_17 : e1515.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1514_17).trans (by with_unfolding_all rfl)

theorem derivative_1516_17 : e1516.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e270) derivative_1515_17) (congrArg (Expr.smartMul e1515) derivative_270_17)).trans (by with_unfolding_all rfl)

theorem derivative_1517_17 : e1517.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e268) derivative_1516_17) (congrArg (Expr.smartMul e1516) derivative_268_17)).trans (by with_unfolding_all rfl)

theorem derivative_1518_17 : e1518.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1517_17) (congrArg (Expr.smartMul e1517) derivative_126_17)).trans (by with_unfolding_all rfl)

theorem derivative_1519_17 : e1519.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1512_17) (congrArg (Expr.smartMul e1512) derivative_67_17)).trans (by with_unfolding_all rfl)

theorem derivative_1520_17 : e1520.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1519_17) (congrArg (Expr.smartMul e1519) derivative_127_17)).trans (by with_unfolding_all rfl)

theorem derivative_1521_17 : e1521.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1518_17 derivative_1520_17).trans (by with_unfolding_all rfl)

theorem derivative_1522_17 : e1522.diff ⟨17, by decide⟩ = e1493 := (congrArg₂ Expr.smartAdd derivative_1505_17 derivative_1521_17).trans (by with_unfolding_all rfl)

theorem derivative_1523_17 : e1523.diff ⟨17, by decide⟩ = e24760 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1522_17) (congrArg (Expr.smartMul e1522) derivative_125_17)).trans (by with_unfolding_all rfl)

theorem derivative_1524_17 : e1524.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1516_17) (congrArg (Expr.smartMul e1516) derivative_101_17)).trans (by with_unfolding_all rfl)

theorem derivative_1525_17 : e1525.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1512_17) (congrArg (Expr.smartMul e1512) derivative_86_17)).trans (by with_unfolding_all rfl)

theorem derivative_1526_17 : e1526.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1525_17).trans (by with_unfolding_all rfl)

theorem derivative_1527_17 : e1527.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1524_17 derivative_1526_17).trans (by with_unfolding_all rfl)

theorem derivative_1528_17 : e1528.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1527_17) (congrArg (Expr.smartMul e1527) derivative_111_17)).trans (by with_unfolding_all rfl)

theorem derivative_1529_17 : e1529.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1512_17) (congrArg (Expr.smartMul e1512) derivative_101_17)).trans (by with_unfolding_all rfl)

theorem derivative_1530_17 : e1530.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1516_17) (congrArg (Expr.smartMul e1516) derivative_86_17)).trans (by with_unfolding_all rfl)

theorem derivative_1531_17 : e1531.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1529_17 derivative_1530_17).trans (by with_unfolding_all rfl)

theorem derivative_1532_17 : e1532.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1531_17) (congrArg (Expr.smartMul e1531) derivative_104_17)).trans (by with_unfolding_all rfl)

theorem derivative_1533_17 : e1533.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1532_17 derivative_1532_17).trans (by with_unfolding_all rfl)

theorem derivative_1534_17 : e1534.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1533_17).trans (by with_unfolding_all rfl)

theorem derivative_1535_17 : e1535.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e307) derivative_1534_17) (congrArg (Expr.smartMul e1534) derivative_307_17)).trans (by with_unfolding_all rfl)

theorem derivative_1536_17 : e1536.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1535_17) (congrArg (Expr.smartMul e1535) derivative_101_17)).trans (by with_unfolding_all rfl)

theorem derivative_1537_17 : e1537.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1531_17) (congrArg (Expr.smartMul e1531) derivative_86_17)).trans (by with_unfolding_all rfl)

theorem derivative_1538_17 : e1538.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1536_17 derivative_1537_17).trans (by with_unfolding_all rfl)

theorem derivative_1539_17 : e1539.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1538_17) (congrArg (Expr.smartMul e1538) derivative_115_17)).trans (by with_unfolding_all rfl)

theorem derivative_1540_17 : e1540.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1528_17 derivative_1539_17).trans (by with_unfolding_all rfl)

theorem derivative_1541_17 : e1541.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e296) derivative_1540_17) (congrArg (Expr.smartMul e1540) derivative_296_17)).trans (by with_unfolding_all rfl)

theorem derivative_1542_17 : e1542.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1541_17) (congrArg (Expr.smartMul e1541) derivative_122_17)).trans (by with_unfolding_all rfl)

theorem derivative_1543_17 : e1543.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1535_17) (congrArg (Expr.smartMul e1535) derivative_97_17)).trans (by with_unfolding_all rfl)

theorem derivative_1544_17 : e1544.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1516_17) (congrArg (Expr.smartMul e1516) derivative_108_17)).trans (by with_unfolding_all rfl)

theorem derivative_1545_17 : e1545.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1543_17 derivative_1544_17).trans (by with_unfolding_all rfl)

theorem derivative_1546_17 : e1546.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1545_17) (congrArg (Expr.smartMul e1545) derivative_124_17)).trans (by with_unfolding_all rfl)

theorem derivative_1547_17 : e1547.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1542_17 derivative_1546_17).trans (by with_unfolding_all rfl)

theorem derivative_1548_17 : e1548.diff ⟨17, by decide⟩ = e24761 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1547_17) (congrArg (Expr.smartMul e1547) derivative_129_17)).trans (by with_unfolding_all rfl)

theorem derivative_1549_17 : e1549.diff ⟨17, by decide⟩ = e24762 := (congrArg₂ Expr.smartAdd derivative_1523_17 derivative_1548_17).trans (by with_unfolding_all rfl)

theorem derivative_1550_17 : e1550.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e331) derivative_1538_17) (congrArg (Expr.smartMul e1538) derivative_331_17)).trans (by with_unfolding_all rfl)

theorem derivative_1551_17 : e1551.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1550_17) (congrArg (Expr.smartMul e1550) derivative_119_17)).trans (by with_unfolding_all rfl)

theorem derivative_1552_17 : e1552.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1531_17) (congrArg (Expr.smartMul e1531) derivative_101_17)).trans (by with_unfolding_all rfl)

theorem derivative_1553_17 : e1553.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1535_17) (congrArg (Expr.smartMul e1535) derivative_86_17)).trans (by with_unfolding_all rfl)

theorem derivative_1554_17 : e1554.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1553_17).trans (by with_unfolding_all rfl)

theorem derivative_1555_17 : e1555.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1552_17 derivative_1554_17).trans (by with_unfolding_all rfl)

theorem derivative_1556_17 : e1556.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1555_17) (congrArg (Expr.smartMul e1555) derivative_120_17)).trans (by with_unfolding_all rfl)

theorem derivative_1557_17 : e1557.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1551_17 derivative_1556_17).trans (by with_unfolding_all rfl)

theorem derivative_1558_17 : e1558.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1557_17) (congrArg (Expr.smartMul e1557) derivative_73_17)).trans (by with_unfolding_all rfl)

theorem derivative_1559_17 : e1559.diff ⟨17, by decide⟩ = e24762 := (congrArg₂ Expr.smartAdd derivative_1549_17 derivative_1558_17).trans (by with_unfolding_all rfl)

theorem derivative_1560_17 : e1560.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1557_17) (congrArg (Expr.smartMul e1557) derivative_121_17)).trans (by with_unfolding_all rfl)

theorem derivative_1561_17 : e1561.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1560_17 derivative_1560_17).trans (by with_unfolding_all rfl)

theorem derivative_1562_17 : e1562.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e351) derivative_1561_17) (congrArg (Expr.smartMul e1561) derivative_351_17)).trans (by with_unfolding_all rfl)

theorem derivative_1563_17 : e1563.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e349) derivative_1562_17) (congrArg (Expr.smartMul e1562) derivative_349_17)).trans (by with_unfolding_all rfl)

theorem derivative_1564_17 : e1564.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1563_17) (congrArg (Expr.smartMul e1563) derivative_121_17)).trans (by with_unfolding_all rfl)

theorem derivative_1565_17 : e1565.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1557_17) (congrArg (Expr.smartMul e1557) derivative_147_17)).trans (by with_unfolding_all rfl)

theorem derivative_1566_17 : e1566.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1564_17 derivative_1565_17).trans (by with_unfolding_all rfl)

theorem derivative_1567_17 : e1567.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1566_17) (congrArg (Expr.smartMul e1566) derivative_148_17)).trans (by with_unfolding_all rfl)

theorem derivative_1568_17 : e1568.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1567_17 derivative_1567_17).trans (by with_unfolding_all rfl)

theorem derivative_1569_17 : e1569.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1568_17).trans (by with_unfolding_all rfl)

theorem derivative_1570_17 : e1570.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e346) derivative_1569_17) (congrArg (Expr.smartMul e1569) derivative_346_17)).trans (by with_unfolding_all rfl)

theorem derivative_1571_17 : e1571.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e344) derivative_1570_17) (congrArg (Expr.smartMul e1570) derivative_344_17)).trans (by with_unfolding_all rfl)

theorem derivative_1572_17 : e1572.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1571_17) (congrArg (Expr.smartMul e1571) derivative_183_17)).trans (by with_unfolding_all rfl)

theorem derivative_1573_17 : e1573.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1566_17) (congrArg (Expr.smartMul e1566) derivative_67_17)).trans (by with_unfolding_all rfl)

theorem derivative_1574_17 : e1574.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1573_17) (congrArg (Expr.smartMul e1573) derivative_184_17)).trans (by with_unfolding_all rfl)

theorem derivative_1575_17 : e1575.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1572_17 derivative_1574_17).trans (by with_unfolding_all rfl)

theorem derivative_1576_17 : e1576.diff ⟨17, by decide⟩ = e24762 := (congrArg₂ Expr.smartAdd derivative_1559_17 derivative_1575_17).trans (by with_unfolding_all rfl)

theorem derivative_1577_17 : e1577.diff ⟨17, by decide⟩ = e24763 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1576_17) (congrArg (Expr.smartMul e1576) derivative_182_17)).trans (by with_unfolding_all rfl)

theorem derivative_1578_17 : e1578.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1570_17) (congrArg (Expr.smartMul e1570) derivative_158_17)).trans (by with_unfolding_all rfl)

theorem derivative_1579_17 : e1579.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1566_17) (congrArg (Expr.smartMul e1566) derivative_143_17)).trans (by with_unfolding_all rfl)

theorem derivative_1580_17 : e1580.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1579_17).trans (by with_unfolding_all rfl)

theorem derivative_1581_17 : e1581.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1578_17 derivative_1580_17).trans (by with_unfolding_all rfl)

theorem derivative_1582_17 : e1582.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1581_17) (congrArg (Expr.smartMul e1581) derivative_168_17)).trans (by with_unfolding_all rfl)

theorem derivative_1583_17 : e1583.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1566_17) (congrArg (Expr.smartMul e1566) derivative_158_17)).trans (by with_unfolding_all rfl)

theorem derivative_1584_17 : e1584.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1570_17) (congrArg (Expr.smartMul e1570) derivative_143_17)).trans (by with_unfolding_all rfl)

theorem derivative_1585_17 : e1585.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1583_17 derivative_1584_17).trans (by with_unfolding_all rfl)

theorem derivative_1586_17 : e1586.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1585_17) (congrArg (Expr.smartMul e1585) derivative_161_17)).trans (by with_unfolding_all rfl)

theorem derivative_1587_17 : e1587.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1586_17 derivative_1586_17).trans (by with_unfolding_all rfl)

theorem derivative_1588_17 : e1588.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1587_17).trans (by with_unfolding_all rfl)

theorem derivative_1589_17 : e1589.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e383) derivative_1588_17) (congrArg (Expr.smartMul e1588) derivative_383_17)).trans (by with_unfolding_all rfl)

theorem derivative_1590_17 : e1590.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1589_17) (congrArg (Expr.smartMul e1589) derivative_158_17)).trans (by with_unfolding_all rfl)

theorem derivative_1591_17 : e1591.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1585_17) (congrArg (Expr.smartMul e1585) derivative_143_17)).trans (by with_unfolding_all rfl)

theorem derivative_1592_17 : e1592.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1590_17 derivative_1591_17).trans (by with_unfolding_all rfl)

theorem derivative_1593_17 : e1593.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1592_17) (congrArg (Expr.smartMul e1592) derivative_172_17)).trans (by with_unfolding_all rfl)

theorem derivative_1594_17 : e1594.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1582_17 derivative_1593_17).trans (by with_unfolding_all rfl)

theorem derivative_1595_17 : e1595.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e372) derivative_1594_17) (congrArg (Expr.smartMul e1594) derivative_372_17)).trans (by with_unfolding_all rfl)

theorem derivative_1596_17 : e1596.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1595_17) (congrArg (Expr.smartMul e1595) derivative_179_17)).trans (by with_unfolding_all rfl)

theorem derivative_1597_17 : e1597.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1589_17) (congrArg (Expr.smartMul e1589) derivative_154_17)).trans (by with_unfolding_all rfl)

theorem derivative_1598_17 : e1598.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1570_17) (congrArg (Expr.smartMul e1570) derivative_165_17)).trans (by with_unfolding_all rfl)

theorem derivative_1599_17 : e1599.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1597_17 derivative_1598_17).trans (by with_unfolding_all rfl)

theorem derivative_1600_17 : e1600.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1599_17) (congrArg (Expr.smartMul e1599) derivative_181_17)).trans (by with_unfolding_all rfl)

theorem derivative_1601_17 : e1601.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1596_17 derivative_1600_17).trans (by with_unfolding_all rfl)

theorem derivative_1602_17 : e1602.diff ⟨17, by decide⟩ = e24764 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1601_17) (congrArg (Expr.smartMul e1601) derivative_186_17)).trans (by with_unfolding_all rfl)

theorem derivative_1603_17 : e1603.diff ⟨17, by decide⟩ = e24765 := (congrArg₂ Expr.smartAdd derivative_1577_17 derivative_1602_17).trans (by with_unfolding_all rfl)

theorem derivative_1604_17 : e1604.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e407) derivative_1592_17) (congrArg (Expr.smartMul e1592) derivative_407_17)).trans (by with_unfolding_all rfl)

theorem derivative_1605_17 : e1605.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1604_17) (congrArg (Expr.smartMul e1604) derivative_176_17)).trans (by with_unfolding_all rfl)

theorem derivative_1606_17 : e1606.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1585_17) (congrArg (Expr.smartMul e1585) derivative_158_17)).trans (by with_unfolding_all rfl)

theorem derivative_1607_17 : e1607.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1589_17) (congrArg (Expr.smartMul e1589) derivative_143_17)).trans (by with_unfolding_all rfl)

theorem derivative_1608_17 : e1608.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_1607_17).trans (by with_unfolding_all rfl)

theorem derivative_1609_17 : e1609.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1606_17 derivative_1608_17).trans (by with_unfolding_all rfl)

theorem derivative_1610_17 : e1610.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1609_17) (congrArg (Expr.smartMul e1609) derivative_177_17)).trans (by with_unfolding_all rfl)

theorem derivative_1611_17 : e1611.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_1605_17 derivative_1610_17).trans (by with_unfolding_all rfl)

theorem derivative_1612_17 : e1612.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1611_17) (congrArg (Expr.smartMul e1611) derivative_188_17)).trans (by with_unfolding_all rfl)

theorem derivative_1613_17 : e1613.diff ⟨17, by decide⟩ = e24765 := (congrArg₂ Expr.smartAdd derivative_1603_17 derivative_1612_17).trans (by with_unfolding_all rfl)

theorem derivative_1614_0 : e1614.diff ⟨0, by decide⟩ = e24767 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_0) (congrArg (Expr.smartMul e66) derivative_125_0)).trans (by with_unfolding_all rfl)

theorem derivative_1615_0 : e1615.diff ⟨0, by decide⟩ = e24770 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1614_0) (congrArg (Expr.smartMul e1614) derivative_182_0)).trans (by with_unfolding_all rfl)

theorem derivative_1614_1 : e1614.diff ⟨1, by decide⟩ = e24771 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_1) (congrArg (Expr.smartMul e66) derivative_125_1)).trans (by with_unfolding_all rfl)

theorem derivative_1615_1 : e1615.diff ⟨1, by decide⟩ = e24774 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1614_1) (congrArg (Expr.smartMul e1614) derivative_182_1)).trans (by with_unfolding_all rfl)

theorem derivative_1614_2 : e1614.diff ⟨2, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_2) (congrArg (Expr.smartMul e66) derivative_125_2)).trans (by with_unfolding_all rfl)

theorem derivative_1615_2 : e1615.diff ⟨2, by decide⟩ = e24775 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1614_2) (congrArg (Expr.smartMul e1614) derivative_182_2)).trans (by with_unfolding_all rfl)

theorem derivative_1614_3 : e1614.diff ⟨3, by decide⟩ = e24777 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_3) (congrArg (Expr.smartMul e66) derivative_125_3)).trans (by with_unfolding_all rfl)

theorem derivative_1615_3 : e1615.diff ⟨3, by decide⟩ = e24780 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1614_3) (congrArg (Expr.smartMul e1614) derivative_182_3)).trans (by with_unfolding_all rfl)

theorem derivative_1614_4 : e1614.diff ⟨4, by decide⟩ = e24781 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_4) (congrArg (Expr.smartMul e66) derivative_125_4)).trans (by with_unfolding_all rfl)

theorem derivative_1615_4 : e1615.diff ⟨4, by decide⟩ = e24784 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1614_4) (congrArg (Expr.smartMul e1614) derivative_182_4)).trans (by with_unfolding_all rfl)

theorem derivative_1614_5 : e1614.diff ⟨5, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_5) (congrArg (Expr.smartMul e66) derivative_125_5)).trans (by with_unfolding_all rfl)

theorem derivative_1615_5 : e1615.diff ⟨5, by decide⟩ = e24785 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1614_5) (congrArg (Expr.smartMul e1614) derivative_182_5)).trans (by with_unfolding_all rfl)

theorem derivative_1614_6 : e1614.diff ⟨6, by decide⟩ = e24787 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_6) (congrArg (Expr.smartMul e66) derivative_125_6)).trans (by with_unfolding_all rfl)

theorem derivative_1615_6 : e1615.diff ⟨6, by decide⟩ = e24790 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1614_6) (congrArg (Expr.smartMul e1614) derivative_182_6)).trans (by with_unfolding_all rfl)

theorem derivative_1614_7 : e1614.diff ⟨7, by decide⟩ = e24791 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_7) (congrArg (Expr.smartMul e66) derivative_125_7)).trans (by with_unfolding_all rfl)

theorem derivative_1615_7 : e1615.diff ⟨7, by decide⟩ = e24794 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1614_7) (congrArg (Expr.smartMul e1614) derivative_182_7)).trans (by with_unfolding_all rfl)

theorem derivative_1614_8 : e1614.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_8) (congrArg (Expr.smartMul e66) derivative_125_8)).trans (by with_unfolding_all rfl)

theorem derivative_1615_8 : e1615.diff ⟨8, by decide⟩ = e24795 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1614_8) (congrArg (Expr.smartMul e1614) derivative_182_8)).trans (by with_unfolding_all rfl)

theorem derivative_1614_9 : e1614.diff ⟨9, by decide⟩ = e24797 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_9) (congrArg (Expr.smartMul e66) derivative_125_9)).trans (by with_unfolding_all rfl)

theorem derivative_1615_9 : e1615.diff ⟨9, by decide⟩ = e24800 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1614_9) (congrArg (Expr.smartMul e1614) derivative_182_9)).trans (by with_unfolding_all rfl)

theorem derivative_1614_10 : e1614.diff ⟨10, by decide⟩ = e24801 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_10) (congrArg (Expr.smartMul e66) derivative_125_10)).trans (by with_unfolding_all rfl)

theorem derivative_1615_10 : e1615.diff ⟨10, by decide⟩ = e24804 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1614_10) (congrArg (Expr.smartMul e1614) derivative_182_10)).trans (by with_unfolding_all rfl)

theorem derivative_1614_11 : e1614.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_11) (congrArg (Expr.smartMul e66) derivative_125_11)).trans (by with_unfolding_all rfl)

theorem derivative_1615_11 : e1615.diff ⟨11, by decide⟩ = e24805 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1614_11) (congrArg (Expr.smartMul e1614) derivative_182_11)).trans (by with_unfolding_all rfl)

theorem derivative_1614_12 : e1614.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_12) (congrArg (Expr.smartMul e66) derivative_125_12)).trans (by with_unfolding_all rfl)

theorem derivative_1615_12 : e1615.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1614_12) (congrArg (Expr.smartMul e1614) derivative_182_12)).trans (by with_unfolding_all rfl)

theorem derivative_1614_13 : e1614.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_13) (congrArg (Expr.smartMul e66) derivative_125_13)).trans (by with_unfolding_all rfl)

theorem derivative_1615_13 : e1615.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1614_13) (congrArg (Expr.smartMul e1614) derivative_182_13)).trans (by with_unfolding_all rfl)

theorem derivative_1614_14 : e1614.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_14) (congrArg (Expr.smartMul e66) derivative_125_14)).trans (by with_unfolding_all rfl)

theorem derivative_1615_14 : e1615.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1614_14) (congrArg (Expr.smartMul e1614) derivative_182_14)).trans (by with_unfolding_all rfl)

theorem derivative_1614_15 : e1614.diff ⟨15, by decide⟩ = e24807 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_15) (congrArg (Expr.smartMul e66) derivative_125_15)).trans (by with_unfolding_all rfl)

theorem derivative_1615_15 : e1615.diff ⟨15, by decide⟩ = e24810 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1614_15) (congrArg (Expr.smartMul e1614) derivative_182_15)).trans (by with_unfolding_all rfl)

theorem derivative_1614_16 : e1614.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_16) (congrArg (Expr.smartMul e66) derivative_125_16)).trans (by with_unfolding_all rfl)

theorem derivative_1615_16 : e1615.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1614_16) (congrArg (Expr.smartMul e1614) derivative_182_16)).trans (by with_unfolding_all rfl)

theorem derivative_1614_17 : e1614.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_17) (congrArg (Expr.smartMul e66) derivative_125_17)).trans (by with_unfolding_all rfl)

theorem derivative_1615_17 : e1615.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1614_17) (congrArg (Expr.smartMul e1614) derivative_182_17)).trans (by with_unfolding_all rfl)

theorem model_identity : e190 = Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩ := by with_unfolding_all rfl

theorem optical_enclosure : Certified box (Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩) b190 := by
  rw [← model_identity]; exact h190

theorem gradient_identity_0 : e190.diff ⟨0, by decide⟩ = e417 := derivative_190_0

theorem hessian_identity_0_0 : e417.diff ⟨0, by decide⟩ = e2018 := derivative_417_0

theorem hessian_identity_0_1 : e417.diff ⟨1, by decide⟩ = e2217 := derivative_417_1

theorem hessian_identity_0_2 : e417.diff ⟨2, by decide⟩ = e2292 := derivative_417_2

theorem hessian_identity_0_3 : e417.diff ⟨3, by decide⟩ = e2638 := derivative_417_3

theorem hessian_identity_0_4 : e417.diff ⟨4, by decide⟩ = e2837 := derivative_417_4

theorem hessian_identity_0_5 : e417.diff ⟨5, by decide⟩ = e2912 := derivative_417_5

theorem hessian_identity_0_6 : e417.diff ⟨6, by decide⟩ = e3260 := derivative_417_6

theorem hessian_identity_0_7 : e417.diff ⟨7, by decide⟩ = e3459 := derivative_417_7

theorem hessian_identity_0_8 : e417.diff ⟨8, by decide⟩ = e3534 := derivative_417_8

theorem hessian_identity_0_9 : e417.diff ⟨9, by decide⟩ = e3852 := derivative_417_9

theorem hessian_identity_0_10 : e417.diff ⟨10, by decide⟩ = e4059 := derivative_417_10

theorem hessian_identity_0_11 : e417.diff ⟨11, by decide⟩ = e4142 := derivative_417_11

theorem hessian_identity_0_12 : e417.diff ⟨12, by decide⟩ = e415 := derivative_417_12

theorem hessian_identity_0_13 : e417.diff ⟨13, by decide⟩ = e4149 := derivative_417_13

theorem hessian_identity_0_14 : e417.diff ⟨14, by decide⟩ = e191 := derivative_417_14

theorem hessian_identity_0_15 : e417.diff ⟨15, by decide⟩ = e4472 := derivative_417_15

theorem hessian_identity_0_16 : e417.diff ⟨16, by decide⟩ = e191 := derivative_417_16

theorem hessian_identity_0_17 : e417.diff ⟨17, by decide⟩ = e4478 := derivative_417_17

theorem gradient_identity_1 : e190.diff ⟨1, by decide⟩ = e518 := derivative_190_1

theorem hessian_identity_1_0 : e518.diff ⟨0, by decide⟩ = e4649 := derivative_518_0

theorem hessian_identity_1_1 : e518.diff ⟨1, by decide⟩ = e4841 := derivative_518_1

theorem hessian_identity_1_2 : e518.diff ⟨2, by decide⟩ = e4906 := derivative_518_2

theorem hessian_identity_1_3 : e518.diff ⟨3, by decide⟩ = e5073 := derivative_518_3

theorem hessian_identity_1_4 : e518.diff ⟨4, by decide⟩ = e5263 := derivative_518_4

theorem hessian_identity_1_5 : e518.diff ⟨5, by decide⟩ = e5328 := derivative_518_5

theorem hessian_identity_1_6 : e518.diff ⟨6, by decide⟩ = e5495 := derivative_518_6

theorem hessian_identity_1_7 : e518.diff ⟨7, by decide⟩ = e5687 := derivative_518_7

theorem hessian_identity_1_8 : e518.diff ⟨8, by decide⟩ = e5752 := derivative_518_8

theorem hessian_identity_1_9 : e518.diff ⟨9, by decide⟩ = e5919 := derivative_518_9

theorem hessian_identity_1_10 : e518.diff ⟨10, by decide⟩ = e6081 := derivative_518_10

theorem hessian_identity_1_11 : e518.diff ⟨11, by decide⟩ = e6148 := derivative_518_11

theorem hessian_identity_1_12 : e518.diff ⟨12, by decide⟩ = e516 := derivative_518_12

theorem hessian_identity_1_13 : e518.diff ⟨13, by decide⟩ = e6153 := derivative_518_13

theorem hessian_identity_1_14 : e518.diff ⟨14, by decide⟩ = e191 := derivative_518_14

theorem hessian_identity_1_15 : e518.diff ⟨15, by decide⟩ = e6320 := derivative_518_15

theorem hessian_identity_1_16 : e518.diff ⟨16, by decide⟩ = e191 := derivative_518_16

theorem hessian_identity_1_17 : e518.diff ⟨17, by decide⟩ = e6324 := derivative_518_17

theorem gradient_identity_2 : e190.diff ⟨2, by decide⟩ = e565 := derivative_190_2

theorem hessian_identity_2_0 : e565.diff ⟨0, by decide⟩ = e6393 := derivative_565_0

theorem hessian_identity_2_1 : e565.diff ⟨1, by decide⟩ = e6458 := derivative_565_1

theorem hessian_identity_2_2 : e565.diff ⟨2, by decide⟩ = e6548 := derivative_565_2

theorem hessian_identity_2_3 : e565.diff ⟨3, by decide⟩ = e6613 := derivative_565_3

theorem hessian_identity_2_4 : e565.diff ⟨4, by decide⟩ = e6678 := derivative_565_4

theorem hessian_identity_2_5 : e565.diff ⟨5, by decide⟩ = e6766 := derivative_565_5

theorem hessian_identity_2_6 : e565.diff ⟨6, by decide⟩ = e6831 := derivative_565_6

theorem hessian_identity_2_7 : e565.diff ⟨7, by decide⟩ = e6896 := derivative_565_7

theorem hessian_identity_2_8 : e565.diff ⟨8, by decide⟩ = e6986 := derivative_565_8

theorem hessian_identity_2_9 : e565.diff ⟨9, by decide⟩ = e7051 := derivative_565_9

theorem hessian_identity_2_10 : e565.diff ⟨10, by decide⟩ = e7116 := derivative_565_10

theorem hessian_identity_2_11 : e565.diff ⟨11, by decide⟩ = e7176 := derivative_565_11

theorem hessian_identity_2_12 : e565.diff ⟨12, by decide⟩ = e563 := derivative_565_12

theorem hessian_identity_2_13 : e565.diff ⟨13, by decide⟩ = e7177 := derivative_565_13

theorem hessian_identity_2_14 : e565.diff ⟨14, by decide⟩ = e191 := derivative_565_14

theorem hessian_identity_2_15 : e565.diff ⟨15, by decide⟩ = e7242 := derivative_565_15

theorem hessian_identity_2_16 : e565.diff ⟨16, by decide⟩ = e191 := derivative_565_16

theorem hessian_identity_2_17 : e565.diff ⟨17, by decide⟩ = e7243 := derivative_565_17

theorem gradient_identity_3 : e190.diff ⟨3, by decide⟩ = e720 := derivative_190_3

theorem hessian_identity_3_0 : e720.diff ⟨0, by decide⟩ = e7534 := derivative_720_0

theorem hessian_identity_3_1 : e720.diff ⟨1, by decide⟩ = e7701 := derivative_720_1

theorem hessian_identity_3_2 : e720.diff ⟨2, by decide⟩ = e7766 := derivative_720_2

theorem hessian_identity_3_3 : e720.diff ⟨3, by decide⟩ = e8058 := derivative_720_3

theorem hessian_identity_3_4 : e720.diff ⟨4, by decide⟩ = e8225 := derivative_720_4

theorem hessian_identity_3_5 : e720.diff ⟨5, by decide⟩ = e8290 := derivative_720_5

theorem hessian_identity_3_6 : e720.diff ⟨6, by decide⟩ = e8580 := derivative_720_6

theorem hessian_identity_3_7 : e720.diff ⟨7, by decide⟩ = e8747 := derivative_720_7

theorem hessian_identity_3_8 : e720.diff ⟨8, by decide⟩ = e8812 := derivative_720_8

theorem hessian_identity_3_9 : e720.diff ⟨9, by decide⟩ = e9076 := derivative_720_9

theorem hessian_identity_3_10 : e720.diff ⟨10, by decide⟩ = e9245 := derivative_720_10

theorem hessian_identity_3_11 : e720.diff ⟨11, by decide⟩ = e9312 := derivative_720_11

theorem hessian_identity_3_12 : e720.diff ⟨12, by decide⟩ = e718 := derivative_720_12

theorem hessian_identity_3_13 : e720.diff ⟨13, by decide⟩ = e9319 := derivative_720_13

theorem hessian_identity_3_14 : e720.diff ⟨14, by decide⟩ = e191 := derivative_720_14

theorem hessian_identity_3_15 : e720.diff ⟨15, by decide⟩ = e9588 := derivative_720_15

theorem hessian_identity_3_16 : e720.diff ⟨16, by decide⟩ = e191 := derivative_720_16

theorem hessian_identity_3_17 : e720.diff ⟨17, by decide⟩ = e9594 := derivative_720_17

theorem gradient_identity_4 : e190.diff ⟨4, by decide⟩ = e821 := derivative_190_4

theorem hessian_identity_4_0 : e821.diff ⟨0, by decide⟩ = e9762 := derivative_821_0

theorem hessian_identity_4_1 : e821.diff ⟨1, by decide⟩ = e9950 := derivative_821_1

theorem hessian_identity_4_2 : e821.diff ⟨2, by decide⟩ = e10015 := derivative_821_2

theorem hessian_identity_4_3 : e821.diff ⟨3, by decide⟩ = e10182 := derivative_821_3

theorem hessian_identity_4_4 : e821.diff ⟨4, by decide⟩ = e10372 := derivative_821_4

theorem hessian_identity_4_5 : e821.diff ⟨5, by decide⟩ = e10437 := derivative_821_5

theorem hessian_identity_4_6 : e821.diff ⟨6, by decide⟩ = e10604 := derivative_821_6

theorem hessian_identity_4_7 : e821.diff ⟨7, by decide⟩ = e10792 := derivative_821_7

theorem hessian_identity_4_8 : e821.diff ⟨8, by decide⟩ = e10857 := derivative_821_8

theorem hessian_identity_4_9 : e821.diff ⟨9, by decide⟩ = e11024 := derivative_821_9

theorem hessian_identity_4_10 : e821.diff ⟨10, by decide⟩ = e11186 := derivative_821_10

theorem hessian_identity_4_11 : e821.diff ⟨11, by decide⟩ = e11253 := derivative_821_11

theorem hessian_identity_4_12 : e821.diff ⟨12, by decide⟩ = e819 := derivative_821_12

theorem hessian_identity_4_13 : e821.diff ⟨13, by decide⟩ = e11258 := derivative_821_13

theorem hessian_identity_4_14 : e821.diff ⟨14, by decide⟩ = e191 := derivative_821_14

theorem hessian_identity_4_15 : e821.diff ⟨15, by decide⟩ = e11425 := derivative_821_15

theorem hessian_identity_4_16 : e821.diff ⟨16, by decide⟩ = e191 := derivative_821_16

theorem hessian_identity_4_17 : e821.diff ⟨17, by decide⟩ = e11429 := derivative_821_17

theorem gradient_identity_5 : e190.diff ⟨5, by decide⟩ = e868 := derivative_190_5

theorem hessian_identity_5_0 : e868.diff ⟨0, by decide⟩ = e11495 := derivative_868_0

theorem hessian_identity_5_1 : e868.diff ⟨1, by decide⟩ = e11560 := derivative_868_1

theorem hessian_identity_5_2 : e868.diff ⟨2, by decide⟩ = e11646 := derivative_868_2

theorem hessian_identity_5_3 : e868.diff ⟨3, by decide⟩ = e11711 := derivative_868_3

theorem hessian_identity_5_4 : e868.diff ⟨4, by decide⟩ = e11776 := derivative_868_4

theorem hessian_identity_5_5 : e868.diff ⟨5, by decide⟩ = e11864 := derivative_868_5

theorem hessian_identity_5_6 : e868.diff ⟨6, by decide⟩ = e11929 := derivative_868_6

theorem hessian_identity_5_7 : e868.diff ⟨7, by decide⟩ = e11994 := derivative_868_7

theorem hessian_identity_5_8 : e868.diff ⟨8, by decide⟩ = e12080 := derivative_868_8

theorem hessian_identity_5_9 : e868.diff ⟨9, by decide⟩ = e12145 := derivative_868_9

theorem hessian_identity_5_10 : e868.diff ⟨10, by decide⟩ = e12210 := derivative_868_10

theorem hessian_identity_5_11 : e868.diff ⟨11, by decide⟩ = e12270 := derivative_868_11

theorem hessian_identity_5_12 : e868.diff ⟨12, by decide⟩ = e866 := derivative_868_12

theorem hessian_identity_5_13 : e868.diff ⟨13, by decide⟩ = e12271 := derivative_868_13

theorem hessian_identity_5_14 : e868.diff ⟨14, by decide⟩ = e191 := derivative_868_14

theorem hessian_identity_5_15 : e868.diff ⟨15, by decide⟩ = e12336 := derivative_868_15

theorem hessian_identity_5_16 : e868.diff ⟨16, by decide⟩ = e191 := derivative_868_16

theorem hessian_identity_5_17 : e868.diff ⟨17, by decide⟩ = e12337 := derivative_868_17

theorem gradient_identity_6 : e190.diff ⟨6, by decide⟩ = e1023 := derivative_190_6

theorem hessian_identity_6_0 : e1023.diff ⟨0, by decide⟩ = e12628 := derivative_1023_0

theorem hessian_identity_6_1 : e1023.diff ⟨1, by decide⟩ = e12795 := derivative_1023_1

theorem hessian_identity_6_2 : e1023.diff ⟨2, by decide⟩ = e12860 := derivative_1023_2

theorem hessian_identity_6_3 : e1023.diff ⟨3, by decide⟩ = e13150 := derivative_1023_3

theorem hessian_identity_6_4 : e1023.diff ⟨4, by decide⟩ = e13317 := derivative_1023_4

theorem hessian_identity_6_5 : e1023.diff ⟨5, by decide⟩ = e13382 := derivative_1023_5

theorem hessian_identity_6_6 : e1023.diff ⟨6, by decide⟩ = e13673 := derivative_1023_6

theorem hessian_identity_6_7 : e1023.diff ⟨7, by decide⟩ = e13840 := derivative_1023_7

theorem hessian_identity_6_8 : e1023.diff ⟨8, by decide⟩ = e13905 := derivative_1023_8

theorem hessian_identity_6_9 : e1023.diff ⟨9, by decide⟩ = e14169 := derivative_1023_9

theorem hessian_identity_6_10 : e1023.diff ⟨10, by decide⟩ = e14338 := derivative_1023_10

theorem hessian_identity_6_11 : e1023.diff ⟨11, by decide⟩ = e14405 := derivative_1023_11

theorem hessian_identity_6_12 : e1023.diff ⟨12, by decide⟩ = e1021 := derivative_1023_12

theorem hessian_identity_6_13 : e1023.diff ⟨13, by decide⟩ = e14412 := derivative_1023_13

theorem hessian_identity_6_14 : e1023.diff ⟨14, by decide⟩ = e191 := derivative_1023_14

theorem hessian_identity_6_15 : e1023.diff ⟨15, by decide⟩ = e14681 := derivative_1023_15

theorem hessian_identity_6_16 : e1023.diff ⟨16, by decide⟩ = e191 := derivative_1023_16

theorem hessian_identity_6_17 : e1023.diff ⟨17, by decide⟩ = e14687 := derivative_1023_17

theorem gradient_identity_7 : e190.diff ⟨7, by decide⟩ = e1124 := derivative_190_7

theorem hessian_identity_7_0 : e1124.diff ⟨0, by decide⟩ = e14854 := derivative_1124_0

theorem hessian_identity_7_1 : e1124.diff ⟨1, by decide⟩ = e15043 := derivative_1124_1

theorem hessian_identity_7_2 : e1124.diff ⟨2, by decide⟩ = e15108 := derivative_1124_2

theorem hessian_identity_7_3 : e1124.diff ⟨3, by decide⟩ = e15275 := derivative_1124_3

theorem hessian_identity_7_4 : e1124.diff ⟨4, by decide⟩ = e15463 := derivative_1124_4

theorem hessian_identity_7_5 : e1124.diff ⟨5, by decide⟩ = e15528 := derivative_1124_5

theorem hessian_identity_7_6 : e1124.diff ⟨6, by decide⟩ = e15695 := derivative_1124_6

theorem hessian_identity_7_7 : e1124.diff ⟨7, by decide⟩ = e15884 := derivative_1124_7

theorem hessian_identity_7_8 : e1124.diff ⟨8, by decide⟩ = e15949 := derivative_1124_8

theorem hessian_identity_7_9 : e1124.diff ⟨9, by decide⟩ = e16116 := derivative_1124_9

theorem hessian_identity_7_10 : e1124.diff ⟨10, by decide⟩ = e16278 := derivative_1124_10

theorem hessian_identity_7_11 : e1124.diff ⟨11, by decide⟩ = e16345 := derivative_1124_11

theorem hessian_identity_7_12 : e1124.diff ⟨12, by decide⟩ = e1122 := derivative_1124_12

theorem hessian_identity_7_13 : e1124.diff ⟨13, by decide⟩ = e16350 := derivative_1124_13

theorem hessian_identity_7_14 : e1124.diff ⟨14, by decide⟩ = e191 := derivative_1124_14

theorem hessian_identity_7_15 : e1124.diff ⟨15, by decide⟩ = e16517 := derivative_1124_15

theorem hessian_identity_7_16 : e1124.diff ⟨16, by decide⟩ = e191 := derivative_1124_16

theorem hessian_identity_7_17 : e1124.diff ⟨17, by decide⟩ = e16521 := derivative_1124_17

theorem gradient_identity_8 : e190.diff ⟨8, by decide⟩ = e1171 := derivative_190_8

theorem hessian_identity_8_0 : e1171.diff ⟨0, by decide⟩ = e16586 := derivative_1171_0

theorem hessian_identity_8_1 : e1171.diff ⟨1, by decide⟩ = e16651 := derivative_1171_1

theorem hessian_identity_8_2 : e1171.diff ⟨2, by decide⟩ = e16738 := derivative_1171_2

theorem hessian_identity_8_3 : e1171.diff ⟨3, by decide⟩ = e16803 := derivative_1171_3

theorem hessian_identity_8_4 : e1171.diff ⟨4, by decide⟩ = e16868 := derivative_1171_4

theorem hessian_identity_8_5 : e1171.diff ⟨5, by decide⟩ = e16954 := derivative_1171_5

theorem hessian_identity_8_6 : e1171.diff ⟨6, by decide⟩ = e17019 := derivative_1171_6

theorem hessian_identity_8_7 : e1171.diff ⟨7, by decide⟩ = e17084 := derivative_1171_7

theorem hessian_identity_8_8 : e1171.diff ⟨8, by decide⟩ = e17171 := derivative_1171_8

theorem hessian_identity_8_9 : e1171.diff ⟨9, by decide⟩ = e17236 := derivative_1171_9

theorem hessian_identity_8_10 : e1171.diff ⟨10, by decide⟩ = e17301 := derivative_1171_10

theorem hessian_identity_8_11 : e1171.diff ⟨11, by decide⟩ = e17361 := derivative_1171_11

theorem hessian_identity_8_12 : e1171.diff ⟨12, by decide⟩ = e1169 := derivative_1171_12

theorem hessian_identity_8_13 : e1171.diff ⟨13, by decide⟩ = e17362 := derivative_1171_13

theorem hessian_identity_8_14 : e1171.diff ⟨14, by decide⟩ = e191 := derivative_1171_14

theorem hessian_identity_8_15 : e1171.diff ⟨15, by decide⟩ = e17427 := derivative_1171_15

theorem hessian_identity_8_16 : e1171.diff ⟨16, by decide⟩ = e191 := derivative_1171_16

theorem hessian_identity_8_17 : e1171.diff ⟨17, by decide⟩ = e17428 := derivative_1171_17

theorem gradient_identity_9 : e190.diff ⟨9, by decide⟩ = e1315 := derivative_190_9

theorem hessian_identity_9_0 : e1315.diff ⟨0, by decide⟩ = e17698 := derivative_1315_0

theorem hessian_identity_9_1 : e1315.diff ⟨1, by decide⟩ = e17865 := derivative_1315_1

theorem hessian_identity_9_2 : e1315.diff ⟨2, by decide⟩ = e17930 := derivative_1315_2

theorem hessian_identity_9_3 : e1315.diff ⟨3, by decide⟩ = e18194 := derivative_1315_3

theorem hessian_identity_9_4 : e1315.diff ⟨4, by decide⟩ = e18361 := derivative_1315_4

theorem hessian_identity_9_5 : e1315.diff ⟨5, by decide⟩ = e18426 := derivative_1315_5

theorem hessian_identity_9_6 : e1315.diff ⟨6, by decide⟩ = e18690 := derivative_1315_6

theorem hessian_identity_9_7 : e1315.diff ⟨7, by decide⟩ = e18857 := derivative_1315_7

theorem hessian_identity_9_8 : e1315.diff ⟨8, by decide⟩ = e18922 := derivative_1315_8

theorem hessian_identity_9_9 : e1315.diff ⟨9, by decide⟩ = e19200 := derivative_1315_9

theorem hessian_identity_9_10 : e1315.diff ⟨10, by decide⟩ = e19369 := derivative_1315_10

theorem hessian_identity_9_11 : e1315.diff ⟨11, by decide⟩ = e19436 := derivative_1315_11

theorem hessian_identity_9_12 : e1315.diff ⟨12, by decide⟩ = e1313 := derivative_1315_12

theorem hessian_identity_9_13 : e1315.diff ⟨13, by decide⟩ = e19443 := derivative_1315_13

theorem hessian_identity_9_14 : e1315.diff ⟨14, by decide⟩ = e191 := derivative_1315_14

theorem hessian_identity_9_15 : e1315.diff ⟨15, by decide⟩ = e19720 := derivative_1315_15

theorem hessian_identity_9_16 : e1315.diff ⟨16, by decide⟩ = e191 := derivative_1315_16

theorem hessian_identity_9_17 : e1315.diff ⟨17, by decide⟩ = e19726 := derivative_1315_17

theorem gradient_identity_10 : e190.diff ⟨10, by decide⟩ = e1405 := derivative_190_10

theorem hessian_identity_10_0 : e1405.diff ⟨0, by decide⟩ = e19895 := derivative_1405_0

theorem hessian_identity_10_1 : e1405.diff ⟨1, by decide⟩ = e20057 := derivative_1405_1

theorem hessian_identity_10_2 : e1405.diff ⟨2, by decide⟩ = e20122 := derivative_1405_2

theorem hessian_identity_10_3 : e1405.diff ⟨3, by decide⟩ = e20291 := derivative_1405_3

theorem hessian_identity_10_4 : e1405.diff ⟨4, by decide⟩ = e20453 := derivative_1405_4

theorem hessian_identity_10_5 : e1405.diff ⟨5, by decide⟩ = e20518 := derivative_1405_5

theorem hessian_identity_10_6 : e1405.diff ⟨6, by decide⟩ = e20687 := derivative_1405_6

theorem hessian_identity_10_7 : e1405.diff ⟨7, by decide⟩ = e20849 := derivative_1405_7

theorem hessian_identity_10_8 : e1405.diff ⟨8, by decide⟩ = e20914 := derivative_1405_8

theorem hessian_identity_10_9 : e1405.diff ⟨9, by decide⟩ = e21083 := derivative_1405_9

theorem hessian_identity_10_10 : e1405.diff ⟨10, by decide⟩ = e21252 := derivative_1405_10

theorem hessian_identity_10_11 : e1405.diff ⟨11, by decide⟩ = e21319 := derivative_1405_11

theorem hessian_identity_10_12 : e1405.diff ⟨12, by decide⟩ = e1403 := derivative_1405_12

theorem hessian_identity_10_13 : e1405.diff ⟨13, by decide⟩ = e21324 := derivative_1405_13

theorem hessian_identity_10_14 : e1405.diff ⟨14, by decide⟩ = e191 := derivative_1405_14

theorem hessian_identity_10_15 : e1405.diff ⟨15, by decide⟩ = e21493 := derivative_1405_15

theorem hessian_identity_10_16 : e1405.diff ⟨16, by decide⟩ = e191 := derivative_1405_16

theorem hessian_identity_10_17 : e1405.diff ⟨17, by decide⟩ = e21497 := derivative_1405_17

theorem gradient_identity_11 : e190.diff ⟨11, by decide⟩ = e1441 := derivative_190_11

theorem hessian_identity_11_0 : e1441.diff ⟨0, by decide⟩ = e21564 := derivative_1441_0

theorem hessian_identity_11_1 : e1441.diff ⟨1, by decide⟩ = e21631 := derivative_1441_1

theorem hessian_identity_11_2 : e1441.diff ⟨2, by decide⟩ = e21691 := derivative_1441_2

theorem hessian_identity_11_3 : e1441.diff ⟨3, by decide⟩ = e21758 := derivative_1441_3

theorem hessian_identity_11_4 : e1441.diff ⟨4, by decide⟩ = e21825 := derivative_1441_4

theorem hessian_identity_11_5 : e1441.diff ⟨5, by decide⟩ = e21885 := derivative_1441_5

theorem hessian_identity_11_6 : e1441.diff ⟨6, by decide⟩ = e21952 := derivative_1441_6

theorem hessian_identity_11_7 : e1441.diff ⟨7, by decide⟩ = e22019 := derivative_1441_7

theorem hessian_identity_11_8 : e1441.diff ⟨8, by decide⟩ = e22079 := derivative_1441_8

theorem hessian_identity_11_9 : e1441.diff ⟨9, by decide⟩ = e22146 := derivative_1441_9

theorem hessian_identity_11_10 : e1441.diff ⟨10, by decide⟩ = e22213 := derivative_1441_10

theorem hessian_identity_11_11 : e1441.diff ⟨11, by decide⟩ = e22280 := derivative_1441_11

theorem hessian_identity_11_12 : e1441.diff ⟨12, by decide⟩ = e1439 := derivative_1441_12

theorem hessian_identity_11_13 : e1441.diff ⟨13, by decide⟩ = e22281 := derivative_1441_13

theorem hessian_identity_11_14 : e1441.diff ⟨14, by decide⟩ = e191 := derivative_1441_14

theorem hessian_identity_11_15 : e1441.diff ⟨15, by decide⟩ = e22348 := derivative_1441_15

theorem hessian_identity_11_16 : e1441.diff ⟨16, by decide⟩ = e191 := derivative_1441_16

theorem hessian_identity_11_17 : e1441.diff ⟨17, by decide⟩ = e22349 := derivative_1441_17

theorem gradient_identity_12 : e190.diff ⟨12, by decide⟩ = e178 := derivative_190_12

theorem hessian_identity_12_0 : e178.diff ⟨0, by decide⟩ = e415 := derivative_178_0

theorem hessian_identity_12_1 : e178.diff ⟨1, by decide⟩ = e516 := derivative_178_1

theorem hessian_identity_12_2 : e178.diff ⟨2, by decide⟩ = e563 := derivative_178_2

theorem hessian_identity_12_3 : e178.diff ⟨3, by decide⟩ = e718 := derivative_178_3

theorem hessian_identity_12_4 : e178.diff ⟨4, by decide⟩ = e819 := derivative_178_4

theorem hessian_identity_12_5 : e178.diff ⟨5, by decide⟩ = e866 := derivative_178_5

theorem hessian_identity_12_6 : e178.diff ⟨6, by decide⟩ = e1021 := derivative_178_6

theorem hessian_identity_12_7 : e178.diff ⟨7, by decide⟩ = e1122 := derivative_178_7

theorem hessian_identity_12_8 : e178.diff ⟨8, by decide⟩ = e1169 := derivative_178_8

theorem hessian_identity_12_9 : e178.diff ⟨9, by decide⟩ = e1313 := derivative_178_9

theorem hessian_identity_12_10 : e178.diff ⟨10, by decide⟩ = e1403 := derivative_178_10

theorem hessian_identity_12_11 : e178.diff ⟨11, by decide⟩ = e1439 := derivative_178_11

theorem hessian_identity_12_12 : e178.diff ⟨12, by decide⟩ = e191 := derivative_178_12

theorem hessian_identity_12_13 : e178.diff ⟨13, by decide⟩ = e191 := derivative_178_13

theorem hessian_identity_12_14 : e178.diff ⟨14, by decide⟩ = e191 := derivative_178_14

theorem hessian_identity_12_15 : e178.diff ⟨15, by decide⟩ = e1611 := derivative_178_15

theorem hessian_identity_12_16 : e178.diff ⟨16, by decide⟩ = e191 := derivative_178_16

theorem hessian_identity_12_17 : e178.diff ⟨17, by decide⟩ = e191 := derivative_178_17

theorem gradient_identity_13 : e190.diff ⟨13, by decide⟩ = e1444 := derivative_190_13

theorem hessian_identity_13_0 : e1444.diff ⟨0, by decide⟩ = e22355 := derivative_1444_0

theorem hessian_identity_13_1 : e1444.diff ⟨1, by decide⟩ = e22360 := derivative_1444_1

theorem hessian_identity_13_2 : e1444.diff ⟨2, by decide⟩ = e22361 := derivative_1444_2

theorem hessian_identity_13_3 : e1444.diff ⟨3, by decide⟩ = e22367 := derivative_1444_3

theorem hessian_identity_13_4 : e1444.diff ⟨4, by decide⟩ = e22372 := derivative_1444_4

theorem hessian_identity_13_5 : e1444.diff ⟨5, by decide⟩ = e22373 := derivative_1444_5

theorem hessian_identity_13_6 : e1444.diff ⟨6, by decide⟩ = e22379 := derivative_1444_6

theorem hessian_identity_13_7 : e1444.diff ⟨7, by decide⟩ = e22384 := derivative_1444_7

theorem hessian_identity_13_8 : e1444.diff ⟨8, by decide⟩ = e22385 := derivative_1444_8

theorem hessian_identity_13_9 : e1444.diff ⟨9, by decide⟩ = e22391 := derivative_1444_9

theorem hessian_identity_13_10 : e1444.diff ⟨10, by decide⟩ = e22396 := derivative_1444_10

theorem hessian_identity_13_11 : e1444.diff ⟨11, by decide⟩ = e22397 := derivative_1444_11

theorem hessian_identity_13_12 : e1444.diff ⟨12, by decide⟩ = e191 := derivative_1444_12

theorem hessian_identity_13_13 : e1444.diff ⟨13, by decide⟩ = e191 := derivative_1444_13

theorem hessian_identity_13_14 : e1444.diff ⟨14, by decide⟩ = e191 := derivative_1444_14

theorem hessian_identity_13_15 : e1444.diff ⟨15, by decide⟩ = e22404 := derivative_1444_15

theorem hessian_identity_13_16 : e1444.diff ⟨16, by decide⟩ = e191 := derivative_1444_16

theorem hessian_identity_13_17 : e1444.diff ⟨17, by decide⟩ = e191 := derivative_1444_17

theorem gradient_identity_14 : e190.diff ⟨14, by decide⟩ = e191 := derivative_190_14

theorem hessian_identity_14_0 : e191.diff ⟨0, by decide⟩ = e191 := derivative_191_0

theorem hessian_identity_14_1 : e191.diff ⟨1, by decide⟩ = e191 := derivative_191_1

theorem hessian_identity_14_2 : e191.diff ⟨2, by decide⟩ = e191 := derivative_191_2

theorem hessian_identity_14_3 : e191.diff ⟨3, by decide⟩ = e191 := derivative_191_3

theorem hessian_identity_14_4 : e191.diff ⟨4, by decide⟩ = e191 := derivative_191_4

theorem hessian_identity_14_5 : e191.diff ⟨5, by decide⟩ = e191 := derivative_191_5

theorem hessian_identity_14_6 : e191.diff ⟨6, by decide⟩ = e191 := derivative_191_6

theorem hessian_identity_14_7 : e191.diff ⟨7, by decide⟩ = e191 := derivative_191_7

theorem hessian_identity_14_8 : e191.diff ⟨8, by decide⟩ = e191 := derivative_191_8

theorem hessian_identity_14_9 : e191.diff ⟨9, by decide⟩ = e191 := derivative_191_9

theorem hessian_identity_14_10 : e191.diff ⟨10, by decide⟩ = e191 := derivative_191_10

theorem hessian_identity_14_11 : e191.diff ⟨11, by decide⟩ = e191 := derivative_191_11

theorem hessian_identity_14_12 : e191.diff ⟨12, by decide⟩ = e191 := derivative_191_12

theorem hessian_identity_14_13 : e191.diff ⟨13, by decide⟩ = e191 := derivative_191_13

theorem hessian_identity_14_14 : e191.diff ⟨14, by decide⟩ = e191 := derivative_191_14

theorem hessian_identity_14_15 : e191.diff ⟨15, by decide⟩ = e191 := derivative_191_15

theorem hessian_identity_14_16 : e191.diff ⟨16, by decide⟩ = e191 := derivative_191_16

theorem hessian_identity_14_17 : e191.diff ⟨17, by decide⟩ = e191 := derivative_191_17

theorem gradient_identity_15 : e190.diff ⟨15, by decide⟩ = e1613 := derivative_190_15

theorem hessian_identity_15_0 : e1613.diff ⟨0, by decide⟩ = e22682 := derivative_1613_0

theorem hessian_identity_15_1 : e1613.diff ⟨1, by decide⟩ = e22849 := derivative_1613_1

theorem hessian_identity_15_2 : e1613.diff ⟨2, by decide⟩ = e22914 := derivative_1613_2

theorem hessian_identity_15_3 : e1613.diff ⟨3, by decide⟩ = e23183 := derivative_1613_3

theorem hessian_identity_15_4 : e1613.diff ⟨4, by decide⟩ = e23350 := derivative_1613_4

theorem hessian_identity_15_5 : e1613.diff ⟨5, by decide⟩ = e23415 := derivative_1613_5

theorem hessian_identity_15_6 : e1613.diff ⟨6, by decide⟩ = e23684 := derivative_1613_6

theorem hessian_identity_15_7 : e1613.diff ⟨7, by decide⟩ = e23851 := derivative_1613_7

theorem hessian_identity_15_8 : e1613.diff ⟨8, by decide⟩ = e23916 := derivative_1613_8

theorem hessian_identity_15_9 : e1613.diff ⟨9, by decide⟩ = e24187 := derivative_1613_9

theorem hessian_identity_15_10 : e1613.diff ⟨10, by decide⟩ = e24356 := derivative_1613_10

theorem hessian_identity_15_11 : e1613.diff ⟨11, by decide⟩ = e24423 := derivative_1613_11

theorem hessian_identity_15_12 : e1613.diff ⟨12, by decide⟩ = e1611 := derivative_1613_12

theorem hessian_identity_15_13 : e1613.diff ⟨13, by decide⟩ = e24429 := derivative_1613_13

theorem hessian_identity_15_14 : e1613.diff ⟨14, by decide⟩ = e191 := derivative_1613_14

theorem hessian_identity_15_15 : e1613.diff ⟨15, by decide⟩ = e24759 := derivative_1613_15

theorem hessian_identity_15_16 : e1613.diff ⟨16, by decide⟩ = e191 := derivative_1613_16

theorem hessian_identity_15_17 : e1613.diff ⟨17, by decide⟩ = e24765 := derivative_1613_17

theorem gradient_identity_16 : e190.diff ⟨16, by decide⟩ = e191 := derivative_190_16

theorem hessian_identity_16_0 : e191.diff ⟨0, by decide⟩ = e191 := derivative_191_0

theorem hessian_identity_16_1 : e191.diff ⟨1, by decide⟩ = e191 := derivative_191_1

theorem hessian_identity_16_2 : e191.diff ⟨2, by decide⟩ = e191 := derivative_191_2

theorem hessian_identity_16_3 : e191.diff ⟨3, by decide⟩ = e191 := derivative_191_3

theorem hessian_identity_16_4 : e191.diff ⟨4, by decide⟩ = e191 := derivative_191_4

theorem hessian_identity_16_5 : e191.diff ⟨5, by decide⟩ = e191 := derivative_191_5

theorem hessian_identity_16_6 : e191.diff ⟨6, by decide⟩ = e191 := derivative_191_6

theorem hessian_identity_16_7 : e191.diff ⟨7, by decide⟩ = e191 := derivative_191_7

theorem hessian_identity_16_8 : e191.diff ⟨8, by decide⟩ = e191 := derivative_191_8

theorem hessian_identity_16_9 : e191.diff ⟨9, by decide⟩ = e191 := derivative_191_9

theorem hessian_identity_16_10 : e191.diff ⟨10, by decide⟩ = e191 := derivative_191_10

theorem hessian_identity_16_11 : e191.diff ⟨11, by decide⟩ = e191 := derivative_191_11

theorem hessian_identity_16_12 : e191.diff ⟨12, by decide⟩ = e191 := derivative_191_12

theorem hessian_identity_16_13 : e191.diff ⟨13, by decide⟩ = e191 := derivative_191_13

theorem hessian_identity_16_14 : e191.diff ⟨14, by decide⟩ = e191 := derivative_191_14

theorem hessian_identity_16_15 : e191.diff ⟨15, by decide⟩ = e191 := derivative_191_15

theorem hessian_identity_16_16 : e191.diff ⟨16, by decide⟩ = e191 := derivative_191_16

theorem hessian_identity_16_17 : e191.diff ⟨17, by decide⟩ = e191 := derivative_191_17

theorem gradient_identity_17 : e190.diff ⟨17, by decide⟩ = e1615 := derivative_190_17

theorem hessian_identity_17_0 : e1615.diff ⟨0, by decide⟩ = e24770 := derivative_1615_0

theorem hessian_identity_17_1 : e1615.diff ⟨1, by decide⟩ = e24774 := derivative_1615_1

theorem hessian_identity_17_2 : e1615.diff ⟨2, by decide⟩ = e24775 := derivative_1615_2

theorem hessian_identity_17_3 : e1615.diff ⟨3, by decide⟩ = e24780 := derivative_1615_3

theorem hessian_identity_17_4 : e1615.diff ⟨4, by decide⟩ = e24784 := derivative_1615_4

theorem hessian_identity_17_5 : e1615.diff ⟨5, by decide⟩ = e24785 := derivative_1615_5

theorem hessian_identity_17_6 : e1615.diff ⟨6, by decide⟩ = e24790 := derivative_1615_6

theorem hessian_identity_17_7 : e1615.diff ⟨7, by decide⟩ = e24794 := derivative_1615_7

theorem hessian_identity_17_8 : e1615.diff ⟨8, by decide⟩ = e24795 := derivative_1615_8

theorem hessian_identity_17_9 : e1615.diff ⟨9, by decide⟩ = e24800 := derivative_1615_9

theorem hessian_identity_17_10 : e1615.diff ⟨10, by decide⟩ = e24804 := derivative_1615_10

theorem hessian_identity_17_11 : e1615.diff ⟨11, by decide⟩ = e24805 := derivative_1615_11

theorem hessian_identity_17_12 : e1615.diff ⟨12, by decide⟩ = e191 := derivative_1615_12

theorem hessian_identity_17_13 : e1615.diff ⟨13, by decide⟩ = e191 := derivative_1615_13

theorem hessian_identity_17_14 : e1615.diff ⟨14, by decide⟩ = e191 := derivative_1615_14

theorem hessian_identity_17_15 : e1615.diff ⟨15, by decide⟩ = e24810 := derivative_1615_15

theorem hessian_identity_17_16 : e1615.diff ⟨16, by decide⟩ = e191 := derivative_1615_16

theorem hessian_identity_17_17 : e1615.diff ⟨17, by decide⟩ = e191 := derivative_1615_17

def gradientBalls : Fin 18 → Ball := ![b417, b518, b565, b720, b821, b868, b1023, b1124, b1171, b1315, b1405, b1441, b178, b1444, b191, b1613, b191, b1615]

theorem gradient_enclosures : ∀ j, Certified box ((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff j) (gradientBalls j) := by
  rw [← model_identity]
  intro j
  fin_cases j
  · rw [gradient_identity_0]; exact h417
  · rw [gradient_identity_1]; exact h518
  · rw [gradient_identity_2]; exact h565
  · rw [gradient_identity_3]; exact h720
  · rw [gradient_identity_4]; exact h821
  · rw [gradient_identity_5]; exact h868
  · rw [gradient_identity_6]; exact h1023
  · rw [gradient_identity_7]; exact h1124
  · rw [gradient_identity_8]; exact h1171
  · rw [gradient_identity_9]; exact h1315
  · rw [gradient_identity_10]; exact h1405
  · rw [gradient_identity_11]; exact h1441
  · rw [gradient_identity_12]; exact h178
  · rw [gradient_identity_13]; exact h1444
  · rw [gradient_identity_14]; exact h191
  · rw [gradient_identity_15]; exact h1613
  · rw [gradient_identity_16]; exact h191
  · rw [gradient_identity_17]; exact h1615

def hessianBalls : Fin 18 → Fin 18 → Ball := ![![b2018, b2217, b2292, b2638, b2837, b2912, b3260, b3459, b3534, b3852, b4059, b4142, b415, b4149, b191, b4472, b191, b4478],
  ![b4649, b4841, b4906, b5073, b5263, b5328, b5495, b5687, b5752, b5919, b6081, b6148, b516, b6153, b191, b6320, b191, b6324],
  ![b6393, b6458, b6548, b6613, b6678, b6766, b6831, b6896, b6986, b7051, b7116, b7176, b563, b7177, b191, b7242, b191, b7243],
  ![b7534, b7701, b7766, b8058, b8225, b8290, b8580, b8747, b8812, b9076, b9245, b9312, b718, b9319, b191, b9588, b191, b9594],
  ![b9762, b9950, b10015, b10182, b10372, b10437, b10604, b10792, b10857, b11024, b11186, b11253, b819, b11258, b191, b11425, b191, b11429],
  ![b11495, b11560, b11646, b11711, b11776, b11864, b11929, b11994, b12080, b12145, b12210, b12270, b866, b12271, b191, b12336, b191, b12337],
  ![b12628, b12795, b12860, b13150, b13317, b13382, b13673, b13840, b13905, b14169, b14338, b14405, b1021, b14412, b191, b14681, b191, b14687],
  ![b14854, b15043, b15108, b15275, b15463, b15528, b15695, b15884, b15949, b16116, b16278, b16345, b1122, b16350, b191, b16517, b191, b16521],
  ![b16586, b16651, b16738, b16803, b16868, b16954, b17019, b17084, b17171, b17236, b17301, b17361, b1169, b17362, b191, b17427, b191, b17428],
  ![b17698, b17865, b17930, b18194, b18361, b18426, b18690, b18857, b18922, b19200, b19369, b19436, b1313, b19443, b191, b19720, b191, b19726],
  ![b19895, b20057, b20122, b20291, b20453, b20518, b20687, b20849, b20914, b21083, b21252, b21319, b1403, b21324, b191, b21493, b191, b21497],
  ![b21564, b21631, b21691, b21758, b21825, b21885, b21952, b22019, b22079, b22146, b22213, b22280, b1439, b22281, b191, b22348, b191, b22349],
  ![b415, b516, b563, b718, b819, b866, b1021, b1122, b1169, b1313, b1403, b1439, b191, b191, b191, b1611, b191, b191],
  ![b22355, b22360, b22361, b22367, b22372, b22373, b22379, b22384, b22385, b22391, b22396, b22397, b191, b191, b191, b22404, b191, b191],
  ![b191, b191, b191, b191, b191, b191, b191, b191, b191, b191, b191, b191, b191, b191, b191, b191, b191, b191],
  ![b22682, b22849, b22914, b23183, b23350, b23415, b23684, b23851, b23916, b24187, b24356, b24423, b1611, b24429, b191, b24759, b191, b24765],
  ![b191, b191, b191, b191, b191, b191, b191, b191, b191, b191, b191, b191, b191, b191, b191, b191, b191, b191],
  ![b24770, b24774, b24775, b24780, b24784, b24785, b24790, b24794, b24795, b24800, b24804, b24805, b191, b191, b191, b24810, b191, b191]]

theorem hessian_row_0 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff ⟨0, by decide⟩).diff k) (hessianBalls ⟨0, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_0, hessian_identity_0_0]; exact h2018
  · rw [gradient_identity_0, hessian_identity_0_1]; exact h2217
  · rw [gradient_identity_0, hessian_identity_0_2]; exact h2292
  · rw [gradient_identity_0, hessian_identity_0_3]; exact h2638
  · rw [gradient_identity_0, hessian_identity_0_4]; exact h2837
  · rw [gradient_identity_0, hessian_identity_0_5]; exact h2912
  · rw [gradient_identity_0, hessian_identity_0_6]; exact h3260
  · rw [gradient_identity_0, hessian_identity_0_7]; exact h3459
  · rw [gradient_identity_0, hessian_identity_0_8]; exact h3534
  · rw [gradient_identity_0, hessian_identity_0_9]; exact h3852
  · rw [gradient_identity_0, hessian_identity_0_10]; exact h4059
  · rw [gradient_identity_0, hessian_identity_0_11]; exact h4142
  · rw [gradient_identity_0, hessian_identity_0_12]; exact h415
  · rw [gradient_identity_0, hessian_identity_0_13]; exact h4149
  · rw [gradient_identity_0, hessian_identity_0_14]; exact h191
  · rw [gradient_identity_0, hessian_identity_0_15]; exact h4472
  · rw [gradient_identity_0, hessian_identity_0_16]; exact h191
  · rw [gradient_identity_0, hessian_identity_0_17]; exact h4478

theorem hessian_row_1 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff ⟨1, by decide⟩).diff k) (hessianBalls ⟨1, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_1, hessian_identity_1_0]; exact h4649
  · rw [gradient_identity_1, hessian_identity_1_1]; exact h4841
  · rw [gradient_identity_1, hessian_identity_1_2]; exact h4906
  · rw [gradient_identity_1, hessian_identity_1_3]; exact h5073
  · rw [gradient_identity_1, hessian_identity_1_4]; exact h5263
  · rw [gradient_identity_1, hessian_identity_1_5]; exact h5328
  · rw [gradient_identity_1, hessian_identity_1_6]; exact h5495
  · rw [gradient_identity_1, hessian_identity_1_7]; exact h5687
  · rw [gradient_identity_1, hessian_identity_1_8]; exact h5752
  · rw [gradient_identity_1, hessian_identity_1_9]; exact h5919
  · rw [gradient_identity_1, hessian_identity_1_10]; exact h6081
  · rw [gradient_identity_1, hessian_identity_1_11]; exact h6148
  · rw [gradient_identity_1, hessian_identity_1_12]; exact h516
  · rw [gradient_identity_1, hessian_identity_1_13]; exact h6153
  · rw [gradient_identity_1, hessian_identity_1_14]; exact h191
  · rw [gradient_identity_1, hessian_identity_1_15]; exact h6320
  · rw [gradient_identity_1, hessian_identity_1_16]; exact h191
  · rw [gradient_identity_1, hessian_identity_1_17]; exact h6324

theorem hessian_row_2 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff ⟨2, by decide⟩).diff k) (hessianBalls ⟨2, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_2, hessian_identity_2_0]; exact h6393
  · rw [gradient_identity_2, hessian_identity_2_1]; exact h6458
  · rw [gradient_identity_2, hessian_identity_2_2]; exact h6548
  · rw [gradient_identity_2, hessian_identity_2_3]; exact h6613
  · rw [gradient_identity_2, hessian_identity_2_4]; exact h6678
  · rw [gradient_identity_2, hessian_identity_2_5]; exact h6766
  · rw [gradient_identity_2, hessian_identity_2_6]; exact h6831
  · rw [gradient_identity_2, hessian_identity_2_7]; exact h6896
  · rw [gradient_identity_2, hessian_identity_2_8]; exact h6986
  · rw [gradient_identity_2, hessian_identity_2_9]; exact h7051
  · rw [gradient_identity_2, hessian_identity_2_10]; exact h7116
  · rw [gradient_identity_2, hessian_identity_2_11]; exact h7176
  · rw [gradient_identity_2, hessian_identity_2_12]; exact h563
  · rw [gradient_identity_2, hessian_identity_2_13]; exact h7177
  · rw [gradient_identity_2, hessian_identity_2_14]; exact h191
  · rw [gradient_identity_2, hessian_identity_2_15]; exact h7242
  · rw [gradient_identity_2, hessian_identity_2_16]; exact h191
  · rw [gradient_identity_2, hessian_identity_2_17]; exact h7243

theorem hessian_row_3 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff ⟨3, by decide⟩).diff k) (hessianBalls ⟨3, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_3, hessian_identity_3_0]; exact h7534
  · rw [gradient_identity_3, hessian_identity_3_1]; exact h7701
  · rw [gradient_identity_3, hessian_identity_3_2]; exact h7766
  · rw [gradient_identity_3, hessian_identity_3_3]; exact h8058
  · rw [gradient_identity_3, hessian_identity_3_4]; exact h8225
  · rw [gradient_identity_3, hessian_identity_3_5]; exact h8290
  · rw [gradient_identity_3, hessian_identity_3_6]; exact h8580
  · rw [gradient_identity_3, hessian_identity_3_7]; exact h8747
  · rw [gradient_identity_3, hessian_identity_3_8]; exact h8812
  · rw [gradient_identity_3, hessian_identity_3_9]; exact h9076
  · rw [gradient_identity_3, hessian_identity_3_10]; exact h9245
  · rw [gradient_identity_3, hessian_identity_3_11]; exact h9312
  · rw [gradient_identity_3, hessian_identity_3_12]; exact h718
  · rw [gradient_identity_3, hessian_identity_3_13]; exact h9319
  · rw [gradient_identity_3, hessian_identity_3_14]; exact h191
  · rw [gradient_identity_3, hessian_identity_3_15]; exact h9588
  · rw [gradient_identity_3, hessian_identity_3_16]; exact h191
  · rw [gradient_identity_3, hessian_identity_3_17]; exact h9594

theorem hessian_row_4 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff ⟨4, by decide⟩).diff k) (hessianBalls ⟨4, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_4, hessian_identity_4_0]; exact h9762
  · rw [gradient_identity_4, hessian_identity_4_1]; exact h9950
  · rw [gradient_identity_4, hessian_identity_4_2]; exact h10015
  · rw [gradient_identity_4, hessian_identity_4_3]; exact h10182
  · rw [gradient_identity_4, hessian_identity_4_4]; exact h10372
  · rw [gradient_identity_4, hessian_identity_4_5]; exact h10437
  · rw [gradient_identity_4, hessian_identity_4_6]; exact h10604
  · rw [gradient_identity_4, hessian_identity_4_7]; exact h10792
  · rw [gradient_identity_4, hessian_identity_4_8]; exact h10857
  · rw [gradient_identity_4, hessian_identity_4_9]; exact h11024
  · rw [gradient_identity_4, hessian_identity_4_10]; exact h11186
  · rw [gradient_identity_4, hessian_identity_4_11]; exact h11253
  · rw [gradient_identity_4, hessian_identity_4_12]; exact h819
  · rw [gradient_identity_4, hessian_identity_4_13]; exact h11258
  · rw [gradient_identity_4, hessian_identity_4_14]; exact h191
  · rw [gradient_identity_4, hessian_identity_4_15]; exact h11425
  · rw [gradient_identity_4, hessian_identity_4_16]; exact h191
  · rw [gradient_identity_4, hessian_identity_4_17]; exact h11429

theorem hessian_row_5 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff ⟨5, by decide⟩).diff k) (hessianBalls ⟨5, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_5, hessian_identity_5_0]; exact h11495
  · rw [gradient_identity_5, hessian_identity_5_1]; exact h11560
  · rw [gradient_identity_5, hessian_identity_5_2]; exact h11646
  · rw [gradient_identity_5, hessian_identity_5_3]; exact h11711
  · rw [gradient_identity_5, hessian_identity_5_4]; exact h11776
  · rw [gradient_identity_5, hessian_identity_5_5]; exact h11864
  · rw [gradient_identity_5, hessian_identity_5_6]; exact h11929
  · rw [gradient_identity_5, hessian_identity_5_7]; exact h11994
  · rw [gradient_identity_5, hessian_identity_5_8]; exact h12080
  · rw [gradient_identity_5, hessian_identity_5_9]; exact h12145
  · rw [gradient_identity_5, hessian_identity_5_10]; exact h12210
  · rw [gradient_identity_5, hessian_identity_5_11]; exact h12270
  · rw [gradient_identity_5, hessian_identity_5_12]; exact h866
  · rw [gradient_identity_5, hessian_identity_5_13]; exact h12271
  · rw [gradient_identity_5, hessian_identity_5_14]; exact h191
  · rw [gradient_identity_5, hessian_identity_5_15]; exact h12336
  · rw [gradient_identity_5, hessian_identity_5_16]; exact h191
  · rw [gradient_identity_5, hessian_identity_5_17]; exact h12337

theorem hessian_row_6 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff ⟨6, by decide⟩).diff k) (hessianBalls ⟨6, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_6, hessian_identity_6_0]; exact h12628
  · rw [gradient_identity_6, hessian_identity_6_1]; exact h12795
  · rw [gradient_identity_6, hessian_identity_6_2]; exact h12860
  · rw [gradient_identity_6, hessian_identity_6_3]; exact h13150
  · rw [gradient_identity_6, hessian_identity_6_4]; exact h13317
  · rw [gradient_identity_6, hessian_identity_6_5]; exact h13382
  · rw [gradient_identity_6, hessian_identity_6_6]; exact h13673
  · rw [gradient_identity_6, hessian_identity_6_7]; exact h13840
  · rw [gradient_identity_6, hessian_identity_6_8]; exact h13905
  · rw [gradient_identity_6, hessian_identity_6_9]; exact h14169
  · rw [gradient_identity_6, hessian_identity_6_10]; exact h14338
  · rw [gradient_identity_6, hessian_identity_6_11]; exact h14405
  · rw [gradient_identity_6, hessian_identity_6_12]; exact h1021
  · rw [gradient_identity_6, hessian_identity_6_13]; exact h14412
  · rw [gradient_identity_6, hessian_identity_6_14]; exact h191
  · rw [gradient_identity_6, hessian_identity_6_15]; exact h14681
  · rw [gradient_identity_6, hessian_identity_6_16]; exact h191
  · rw [gradient_identity_6, hessian_identity_6_17]; exact h14687

theorem hessian_row_7 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff ⟨7, by decide⟩).diff k) (hessianBalls ⟨7, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_7, hessian_identity_7_0]; exact h14854
  · rw [gradient_identity_7, hessian_identity_7_1]; exact h15043
  · rw [gradient_identity_7, hessian_identity_7_2]; exact h15108
  · rw [gradient_identity_7, hessian_identity_7_3]; exact h15275
  · rw [gradient_identity_7, hessian_identity_7_4]; exact h15463
  · rw [gradient_identity_7, hessian_identity_7_5]; exact h15528
  · rw [gradient_identity_7, hessian_identity_7_6]; exact h15695
  · rw [gradient_identity_7, hessian_identity_7_7]; exact h15884
  · rw [gradient_identity_7, hessian_identity_7_8]; exact h15949
  · rw [gradient_identity_7, hessian_identity_7_9]; exact h16116
  · rw [gradient_identity_7, hessian_identity_7_10]; exact h16278
  · rw [gradient_identity_7, hessian_identity_7_11]; exact h16345
  · rw [gradient_identity_7, hessian_identity_7_12]; exact h1122
  · rw [gradient_identity_7, hessian_identity_7_13]; exact h16350
  · rw [gradient_identity_7, hessian_identity_7_14]; exact h191
  · rw [gradient_identity_7, hessian_identity_7_15]; exact h16517
  · rw [gradient_identity_7, hessian_identity_7_16]; exact h191
  · rw [gradient_identity_7, hessian_identity_7_17]; exact h16521

theorem hessian_row_8 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff ⟨8, by decide⟩).diff k) (hessianBalls ⟨8, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_8, hessian_identity_8_0]; exact h16586
  · rw [gradient_identity_8, hessian_identity_8_1]; exact h16651
  · rw [gradient_identity_8, hessian_identity_8_2]; exact h16738
  · rw [gradient_identity_8, hessian_identity_8_3]; exact h16803
  · rw [gradient_identity_8, hessian_identity_8_4]; exact h16868
  · rw [gradient_identity_8, hessian_identity_8_5]; exact h16954
  · rw [gradient_identity_8, hessian_identity_8_6]; exact h17019
  · rw [gradient_identity_8, hessian_identity_8_7]; exact h17084
  · rw [gradient_identity_8, hessian_identity_8_8]; exact h17171
  · rw [gradient_identity_8, hessian_identity_8_9]; exact h17236
  · rw [gradient_identity_8, hessian_identity_8_10]; exact h17301
  · rw [gradient_identity_8, hessian_identity_8_11]; exact h17361
  · rw [gradient_identity_8, hessian_identity_8_12]; exact h1169
  · rw [gradient_identity_8, hessian_identity_8_13]; exact h17362
  · rw [gradient_identity_8, hessian_identity_8_14]; exact h191
  · rw [gradient_identity_8, hessian_identity_8_15]; exact h17427
  · rw [gradient_identity_8, hessian_identity_8_16]; exact h191
  · rw [gradient_identity_8, hessian_identity_8_17]; exact h17428

theorem hessian_row_9 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff ⟨9, by decide⟩).diff k) (hessianBalls ⟨9, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_9, hessian_identity_9_0]; exact h17698
  · rw [gradient_identity_9, hessian_identity_9_1]; exact h17865
  · rw [gradient_identity_9, hessian_identity_9_2]; exact h17930
  · rw [gradient_identity_9, hessian_identity_9_3]; exact h18194
  · rw [gradient_identity_9, hessian_identity_9_4]; exact h18361
  · rw [gradient_identity_9, hessian_identity_9_5]; exact h18426
  · rw [gradient_identity_9, hessian_identity_9_6]; exact h18690
  · rw [gradient_identity_9, hessian_identity_9_7]; exact h18857
  · rw [gradient_identity_9, hessian_identity_9_8]; exact h18922
  · rw [gradient_identity_9, hessian_identity_9_9]; exact h19200
  · rw [gradient_identity_9, hessian_identity_9_10]; exact h19369
  · rw [gradient_identity_9, hessian_identity_9_11]; exact h19436
  · rw [gradient_identity_9, hessian_identity_9_12]; exact h1313
  · rw [gradient_identity_9, hessian_identity_9_13]; exact h19443
  · rw [gradient_identity_9, hessian_identity_9_14]; exact h191
  · rw [gradient_identity_9, hessian_identity_9_15]; exact h19720
  · rw [gradient_identity_9, hessian_identity_9_16]; exact h191
  · rw [gradient_identity_9, hessian_identity_9_17]; exact h19726

theorem hessian_row_10 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff ⟨10, by decide⟩).diff k) (hessianBalls ⟨10, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_10, hessian_identity_10_0]; exact h19895
  · rw [gradient_identity_10, hessian_identity_10_1]; exact h20057
  · rw [gradient_identity_10, hessian_identity_10_2]; exact h20122
  · rw [gradient_identity_10, hessian_identity_10_3]; exact h20291
  · rw [gradient_identity_10, hessian_identity_10_4]; exact h20453
  · rw [gradient_identity_10, hessian_identity_10_5]; exact h20518
  · rw [gradient_identity_10, hessian_identity_10_6]; exact h20687
  · rw [gradient_identity_10, hessian_identity_10_7]; exact h20849
  · rw [gradient_identity_10, hessian_identity_10_8]; exact h20914
  · rw [gradient_identity_10, hessian_identity_10_9]; exact h21083
  · rw [gradient_identity_10, hessian_identity_10_10]; exact h21252
  · rw [gradient_identity_10, hessian_identity_10_11]; exact h21319
  · rw [gradient_identity_10, hessian_identity_10_12]; exact h1403
  · rw [gradient_identity_10, hessian_identity_10_13]; exact h21324
  · rw [gradient_identity_10, hessian_identity_10_14]; exact h191
  · rw [gradient_identity_10, hessian_identity_10_15]; exact h21493
  · rw [gradient_identity_10, hessian_identity_10_16]; exact h191
  · rw [gradient_identity_10, hessian_identity_10_17]; exact h21497

theorem hessian_row_11 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff ⟨11, by decide⟩).diff k) (hessianBalls ⟨11, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_11, hessian_identity_11_0]; exact h21564
  · rw [gradient_identity_11, hessian_identity_11_1]; exact h21631
  · rw [gradient_identity_11, hessian_identity_11_2]; exact h21691
  · rw [gradient_identity_11, hessian_identity_11_3]; exact h21758
  · rw [gradient_identity_11, hessian_identity_11_4]; exact h21825
  · rw [gradient_identity_11, hessian_identity_11_5]; exact h21885
  · rw [gradient_identity_11, hessian_identity_11_6]; exact h21952
  · rw [gradient_identity_11, hessian_identity_11_7]; exact h22019
  · rw [gradient_identity_11, hessian_identity_11_8]; exact h22079
  · rw [gradient_identity_11, hessian_identity_11_9]; exact h22146
  · rw [gradient_identity_11, hessian_identity_11_10]; exact h22213
  · rw [gradient_identity_11, hessian_identity_11_11]; exact h22280
  · rw [gradient_identity_11, hessian_identity_11_12]; exact h1439
  · rw [gradient_identity_11, hessian_identity_11_13]; exact h22281
  · rw [gradient_identity_11, hessian_identity_11_14]; exact h191
  · rw [gradient_identity_11, hessian_identity_11_15]; exact h22348
  · rw [gradient_identity_11, hessian_identity_11_16]; exact h191
  · rw [gradient_identity_11, hessian_identity_11_17]; exact h22349

theorem hessian_row_12 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff ⟨12, by decide⟩).diff k) (hessianBalls ⟨12, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_12, hessian_identity_12_0]; exact h415
  · rw [gradient_identity_12, hessian_identity_12_1]; exact h516
  · rw [gradient_identity_12, hessian_identity_12_2]; exact h563
  · rw [gradient_identity_12, hessian_identity_12_3]; exact h718
  · rw [gradient_identity_12, hessian_identity_12_4]; exact h819
  · rw [gradient_identity_12, hessian_identity_12_5]; exact h866
  · rw [gradient_identity_12, hessian_identity_12_6]; exact h1021
  · rw [gradient_identity_12, hessian_identity_12_7]; exact h1122
  · rw [gradient_identity_12, hessian_identity_12_8]; exact h1169
  · rw [gradient_identity_12, hessian_identity_12_9]; exact h1313
  · rw [gradient_identity_12, hessian_identity_12_10]; exact h1403
  · rw [gradient_identity_12, hessian_identity_12_11]; exact h1439
  · rw [gradient_identity_12, hessian_identity_12_12]; exact h191
  · rw [gradient_identity_12, hessian_identity_12_13]; exact h191
  · rw [gradient_identity_12, hessian_identity_12_14]; exact h191
  · rw [gradient_identity_12, hessian_identity_12_15]; exact h1611
  · rw [gradient_identity_12, hessian_identity_12_16]; exact h191
  · rw [gradient_identity_12, hessian_identity_12_17]; exact h191

theorem hessian_row_13 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff ⟨13, by decide⟩).diff k) (hessianBalls ⟨13, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_13, hessian_identity_13_0]; exact h22355
  · rw [gradient_identity_13, hessian_identity_13_1]; exact h22360
  · rw [gradient_identity_13, hessian_identity_13_2]; exact h22361
  · rw [gradient_identity_13, hessian_identity_13_3]; exact h22367
  · rw [gradient_identity_13, hessian_identity_13_4]; exact h22372
  · rw [gradient_identity_13, hessian_identity_13_5]; exact h22373
  · rw [gradient_identity_13, hessian_identity_13_6]; exact h22379
  · rw [gradient_identity_13, hessian_identity_13_7]; exact h22384
  · rw [gradient_identity_13, hessian_identity_13_8]; exact h22385
  · rw [gradient_identity_13, hessian_identity_13_9]; exact h22391
  · rw [gradient_identity_13, hessian_identity_13_10]; exact h22396
  · rw [gradient_identity_13, hessian_identity_13_11]; exact h22397
  · rw [gradient_identity_13, hessian_identity_13_12]; exact h191
  · rw [gradient_identity_13, hessian_identity_13_13]; exact h191
  · rw [gradient_identity_13, hessian_identity_13_14]; exact h191
  · rw [gradient_identity_13, hessian_identity_13_15]; exact h22404
  · rw [gradient_identity_13, hessian_identity_13_16]; exact h191
  · rw [gradient_identity_13, hessian_identity_13_17]; exact h191

theorem hessian_row_14 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff ⟨14, by decide⟩).diff k) (hessianBalls ⟨14, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_14, hessian_identity_14_0]; exact h191
  · rw [gradient_identity_14, hessian_identity_14_1]; exact h191
  · rw [gradient_identity_14, hessian_identity_14_2]; exact h191
  · rw [gradient_identity_14, hessian_identity_14_3]; exact h191
  · rw [gradient_identity_14, hessian_identity_14_4]; exact h191
  · rw [gradient_identity_14, hessian_identity_14_5]; exact h191
  · rw [gradient_identity_14, hessian_identity_14_6]; exact h191
  · rw [gradient_identity_14, hessian_identity_14_7]; exact h191
  · rw [gradient_identity_14, hessian_identity_14_8]; exact h191
  · rw [gradient_identity_14, hessian_identity_14_9]; exact h191
  · rw [gradient_identity_14, hessian_identity_14_10]; exact h191
  · rw [gradient_identity_14, hessian_identity_14_11]; exact h191
  · rw [gradient_identity_14, hessian_identity_14_12]; exact h191
  · rw [gradient_identity_14, hessian_identity_14_13]; exact h191
  · rw [gradient_identity_14, hessian_identity_14_14]; exact h191
  · rw [gradient_identity_14, hessian_identity_14_15]; exact h191
  · rw [gradient_identity_14, hessian_identity_14_16]; exact h191
  · rw [gradient_identity_14, hessian_identity_14_17]; exact h191

theorem hessian_row_15 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff ⟨15, by decide⟩).diff k) (hessianBalls ⟨15, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_15, hessian_identity_15_0]; exact h22682
  · rw [gradient_identity_15, hessian_identity_15_1]; exact h22849
  · rw [gradient_identity_15, hessian_identity_15_2]; exact h22914
  · rw [gradient_identity_15, hessian_identity_15_3]; exact h23183
  · rw [gradient_identity_15, hessian_identity_15_4]; exact h23350
  · rw [gradient_identity_15, hessian_identity_15_5]; exact h23415
  · rw [gradient_identity_15, hessian_identity_15_6]; exact h23684
  · rw [gradient_identity_15, hessian_identity_15_7]; exact h23851
  · rw [gradient_identity_15, hessian_identity_15_8]; exact h23916
  · rw [gradient_identity_15, hessian_identity_15_9]; exact h24187
  · rw [gradient_identity_15, hessian_identity_15_10]; exact h24356
  · rw [gradient_identity_15, hessian_identity_15_11]; exact h24423
  · rw [gradient_identity_15, hessian_identity_15_12]; exact h1611
  · rw [gradient_identity_15, hessian_identity_15_13]; exact h24429
  · rw [gradient_identity_15, hessian_identity_15_14]; exact h191
  · rw [gradient_identity_15, hessian_identity_15_15]; exact h24759
  · rw [gradient_identity_15, hessian_identity_15_16]; exact h191
  · rw [gradient_identity_15, hessian_identity_15_17]; exact h24765

theorem hessian_row_16 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff ⟨16, by decide⟩).diff k) (hessianBalls ⟨16, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_16, hessian_identity_16_0]; exact h191
  · rw [gradient_identity_16, hessian_identity_16_1]; exact h191
  · rw [gradient_identity_16, hessian_identity_16_2]; exact h191
  · rw [gradient_identity_16, hessian_identity_16_3]; exact h191
  · rw [gradient_identity_16, hessian_identity_16_4]; exact h191
  · rw [gradient_identity_16, hessian_identity_16_5]; exact h191
  · rw [gradient_identity_16, hessian_identity_16_6]; exact h191
  · rw [gradient_identity_16, hessian_identity_16_7]; exact h191
  · rw [gradient_identity_16, hessian_identity_16_8]; exact h191
  · rw [gradient_identity_16, hessian_identity_16_9]; exact h191
  · rw [gradient_identity_16, hessian_identity_16_10]; exact h191
  · rw [gradient_identity_16, hessian_identity_16_11]; exact h191
  · rw [gradient_identity_16, hessian_identity_16_12]; exact h191
  · rw [gradient_identity_16, hessian_identity_16_13]; exact h191
  · rw [gradient_identity_16, hessian_identity_16_14]; exact h191
  · rw [gradient_identity_16, hessian_identity_16_15]; exact h191
  · rw [gradient_identity_16, hessian_identity_16_16]; exact h191
  · rw [gradient_identity_16, hessian_identity_16_17]; exact h191

theorem hessian_row_17 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff ⟨17, by decide⟩).diff k) (hessianBalls ⟨17, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_17, hessian_identity_17_0]; exact h24770
  · rw [gradient_identity_17, hessian_identity_17_1]; exact h24774
  · rw [gradient_identity_17, hessian_identity_17_2]; exact h24775
  · rw [gradient_identity_17, hessian_identity_17_3]; exact h24780
  · rw [gradient_identity_17, hessian_identity_17_4]; exact h24784
  · rw [gradient_identity_17, hessian_identity_17_5]; exact h24785
  · rw [gradient_identity_17, hessian_identity_17_6]; exact h24790
  · rw [gradient_identity_17, hessian_identity_17_7]; exact h24794
  · rw [gradient_identity_17, hessian_identity_17_8]; exact h24795
  · rw [gradient_identity_17, hessian_identity_17_9]; exact h24800
  · rw [gradient_identity_17, hessian_identity_17_10]; exact h24804
  · rw [gradient_identity_17, hessian_identity_17_11]; exact h24805
  · rw [gradient_identity_17, hessian_identity_17_12]; exact h191
  · rw [gradient_identity_17, hessian_identity_17_13]; exact h191
  · rw [gradient_identity_17, hessian_identity_17_14]; exact h191
  · rw [gradient_identity_17, hessian_identity_17_15]; exact h24810
  · rw [gradient_identity_17, hessian_identity_17_16]; exact h191
  · rw [gradient_identity_17, hessian_identity_17_17]; exact h191

theorem hessian_enclosures : ∀ j k, Certified box (((Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩).diff j).diff k) (hessianBalls j k) := by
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

end Risley.P3NineS199A1Box
