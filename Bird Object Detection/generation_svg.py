svg_code = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 540" width="1200" height="540" font-family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
    </marker>
    <marker id="arrow-blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/>
    </marker>
    <marker id="arrow-purple" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#7c3aed"/>
    </marker>
    <filter id="shadow" x="-5%" y="-5%" width="110%" height="115%">
      <feDropShadow dx="0" dy="2" stdDeviation="2.5" flood-color="#0f172a" flood-opacity="0.06"/>
    </filter>
  </defs>

  <!-- Background -->
  <rect width="1200" height="540" fill="#ffffff"/>

  <!-- Title -->
  <text x="600" y="34" text-anchor="middle" font-size="20" font-weight="700" fill="#0f172a">YOLOv1 Architecture (You Only Look Once)</text>
  <text x="600" y="54" text-anchor="middle" font-size="12.5" fill="#64748b">Single-Pass Object Detection: S × S = 7 × 7 Grid, B = 2 Boxes, C = 20 Classes (Pascal VOC)</text>

  <!-- Main Pipeline Container -->
  <rect x="24" y="72" width="1152" height="278" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5" stroke-dasharray="6 4"/>

  <!-- Section Labels -->
  <text x="115" y="96" text-anchor="middle" font-size="11" font-weight="700" fill="#475569" letter-spacing="0.6">INPUT (S×S GRID)</text>
  <text x="415" y="96" text-anchor="middle" font-size="11" font-weight="700" fill="#1d4ed8" letter-spacing="0.6">BACKBONE (24 CONV + 4 MAXPOOL)</text>
  <text x="720" y="96" text-anchor="middle" font-size="11" font-weight="700" fill="#6d28d9" letter-spacing="0.6">FULLY CONNECTED</text>
  <text x="930" y="96" text-anchor="middle" font-size="11" font-weight="700" fill="#0f766e" letter-spacing="0.6">OUTPUT TENSOR</text>
  <text x="1095" y="96" text-anchor="middle" font-size="11" font-weight="700" fill="#be123c" letter-spacing="0.6">POST-PROCESS</text>

  <!-- Divider lines inside main container -->
  <line x1="205" y1="86" x2="205" y2="338" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="4 4"/>
  <line x1="635" y1="86" x2="635" y2="338" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="4 4"/>
  <line x1="815" y1="86" x2="815" y2="338" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="4 4"/>
  <line x1="1015" y1="86" x2="1015" y2="338" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="4 4"/>

  <!-- 1. Input Image with 7x7 Grid -->
  <g transform="translate(52, 130)" filter="url(#shadow)">
    <rect width="126" height="126" rx="6" fill="#e2e8f0" stroke="#334155" stroke-width="1.8"/>
    <!-- Highlighted cell (row 3, col 3) -->
    <rect x="54" y="54" width="18" height="18" fill="#fef08a" fill-opacity="0.85"/>
    <!-- 7x7 grid lines -->
    <g stroke="#64748b" stroke-width="0.7" stroke-opacity="0.7">
      <line x1="18" y1="0" x2="18" y2="126"/><line x1="36" y1="0" x2="36" y2="126"/>
      <line x1="54" y1="0" x2="54" y2="126"/><line x1="72" y1="0" x2="72" y2="126"/>
      <line x1="90" y1="0" x2="90" y2="126"/><line x1="108" y1="0" x2="108" y2="126"/>
      <line x1="0" y1="18" x2="126" y2="18"/><line x1="0" y1="36" x2="126" y2="36"/>
      <line x1="0" y1="54" x2="126" y2="54"/><line x1="0" y1="72" x2="126" y2="72"/>
      <line x1="0" y1="90" x2="126" y2="90"/><line x1="0" y1="108" x2="126" y2="108"/>
    </g>
    <!-- Sample bounding box + center dot -->
    <rect x="30" y="34" width="66" height="58" rx="2" fill="none" stroke="#dc2626" stroke-width="2"/>
    <circle cx="63" cy="63" r="3.5" fill="#dc2626"/>
  </g>
  <text x="115" y="276" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">448 × 448 × 3</text>
  <text x="115" y="294" text-anchor="middle" font-size="10.5" fill="#64748b">7 × 7 = 49 cells</text>
  <text x="115" y="310" text-anchor="middle" font-size="10" fill="#b91c1c">● object center → cell</text>

  <!-- Arrow Input -> Conv1 -->
  <line x1="180" y1="193" x2="220" y2="193" stroke="#334155" stroke-width="1.8" marker-end="url(#arrow)"/>

  <!-- 2. Backbone Conv Blocks -->
  <!-- Stage 1 -->
  <g filter="url(#shadow)">
    <rect x="224" y="130" width="60" height="126" rx="7" fill="#dbeafe" stroke="#2563eb" stroke-width="1.6"/>
  </g>
  <text x="254" y="176" text-anchor="middle" font-size="11" font-weight="700" fill="#1e3a8a">Conv</text>
  <text x="254" y="191" text-anchor="middle" font-size="10" fill="#1e40af">7×7, s=2</text>
  <text x="254" y="206" text-anchor="middle" font-size="9.5" fill="#1d4ed8">+ MaxPool</text>
  <text x="254" y="274" text-anchor="middle" font-size="10" font-weight="600" fill="#334155">112×112×64</text>

  <line x1="284" y1="193" x2="306" y2="193" stroke="#2563eb" stroke-width="1.6" marker-end="url(#arrow-blue)"/>

  <!-- Stage 2 -->
  <g filter="url(#shadow)">
    <rect x="310" y="140" width="58" height="106" rx="7" fill="#dbeafe" stroke="#2563eb" stroke-width="1.6"/>
  </g>
  <text x="339" y="180" text-anchor="middle" font-size="11" font-weight="700" fill="#1e3a8a">Conv</text>
  <text x="339" y="195" text-anchor="middle" font-size="10" fill="#1e40af">3×3</text>
  <text x="339" y="210" text-anchor="middle" font-size="9.5" fill="#1d4ed8">+ MaxPool</text>
  <text x="339" y="264" text-anchor="middle" font-size="10" font-weight="600" fill="#334155">56×56×192</text>

  <line x1="368" y1="193" x2="390" y2="193" stroke="#2563eb" stroke-width="1.6" marker-end="url(#arrow-blue)"/>

  <!-- Stage 3 -->
  <g filter="url(#shadow)">
    <rect x="394" y="148" width="66" height="90" rx="7" fill="#bfdbfe" stroke="#2563eb" stroke-width="1.6"/>
  </g>
  <text x="427" y="179" text-anchor="middle" font-size="11" font-weight="700" fill="#1e3a8a">4× Conv</text>
  <text x="427" y="194" text-anchor="middle" font-size="9.5" fill="#1e40af">1×1 &amp; 3×3</text>
  <text x="427" y="209" text-anchor="middle" font-size="9.5" fill="#1d4ed8">+ MaxPool</text>
  <text x="427" y="256" text-anchor="middle" font-size="10" font-weight="600" fill="#334155">28×28×512</text>

  <line x1="460" y1="193" x2="482" y2="193" stroke="#2563eb" stroke-width="1.6" marker-end="url(#arrow-blue)"/>

  <!-- Stage 4 -->
  <g filter="url(#shadow)">
    <rect x="486" y="156" width="66" height="74" rx="7" fill="#bfdbfe" stroke="#2563eb" stroke-width="1.6"/>
  </g>
  <text x="519" y="182" text-anchor="middle" font-size="11" font-weight="700" fill="#1e3a8a">10× Conv</text>
  <text x="519" y="197" text-anchor="middle" font-size="9.5" fill="#1e40af">1×1 &amp; 3×3</text>
  <text x="519" y="212" text-anchor="middle" font-size="9.5" fill="#1d4ed8">+ MaxPool</text>
  <text x="519" y="248" text-anchor="middle" font-size="10" font-weight="600" fill="#334155">14×14×1024</text>

  <line x1="552" y1="193" x2="572" y2="193" stroke="#2563eb" stroke-width="1.6" marker-end="url(#arrow-blue)"/>

  <!-- Stage 5 -->
  <g filter="url(#shadow)">
    <rect x="576" y="164" width="46" height="58" rx="7" fill="#93c5fd" stroke="#1d4ed8" stroke-width="1.6"/>
  </g>
  <text x="599" y="188" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1e3a8a">6× Conv</text>
  <text x="599" y="203" text-anchor="middle" font-size="9" fill="#1e40af">3×3, s=2</text>
  <text x="599" y="240" text-anchor="middle" font-size="9.8" font-weight="600" fill="#334155">7×7×1024</text>

  <text x="422" y="314" text-anchor="middle" font-size="10.5" fill="#475569">Activation: Leaky ReLU (α = 0.1) in all hidden layers</text>

  <!-- Arrow Backbone -> FC1 -->
  <line x1="622" y1="193" x2="651" y2="193" stroke="#334155" stroke-width="1.8" marker-end="url(#arrow)"/>

  <!-- 3. Fully Connected Layers -->
  <g filter="url(#shadow)">
    <rect x="655" y="138" width="48" height="110" rx="7" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.6"/>
  </g>
  <text x="679" y="187" text-anchor="middle" font-size="11" font-weight="700" fill="#5b21b6">FC 1</text>
  <text x="679" y="204" text-anchor="middle" font-size="9.5" fill="#6d28d9">4096</text>
  <text x="679" y="266" text-anchor="middle" font-size="9.5" fill="#64748b">+ Dropout</text>

  <line x1="703" y1="193" x2="730" y2="193" stroke="#7c3aed" stroke-width="1.6" marker-end="url(#arrow-purple)"/>

  <g filter="url(#shadow)">
    <rect x="734" y="150" width="52" height="86" rx="7" fill="#ddd6fe" stroke="#7c3aed" stroke-width="1.6"/>
  </g>
  <text x="760" y="189" text-anchor="middle" font-size="11" font-weight="700" fill="#5b21b6">FC 2</text>
  <text x="760" y="206" text-anchor="middle" font-size="9.5" fill="#6d28d9">1470</text>
  <text x="760" y="254" text-anchor="middle" font-size="9.5" fill="#64748b">linear</text>

  <text x="718" y="314" text-anchor="middle" font-size="10" fill="#5b21b6">7×7×30 = 1470</text>

  <!-- Arrow FC2 -> Output Tensor -->
  <line x1="786" y1="193" x2="835" y2="193" stroke="#334155" stroke-width="1.8" marker-end="url(#arrow)"/>
  <text x="810" y="184" text-anchor="middle" font-size="9" font-weight="600" fill="#475569">Reshape</text>

  <!-- 4. Output 3D Tensor (7x7x30) -->
  <g transform="translate(860, 146)" filter="url(#shadow)">
    <!-- 3D depth effect -->
    <polygon points="84,0 112,-18 112,66 84,84" fill="#14b8a6" stroke="#0f766e" stroke-width="1.4"/>
    <polygon points="0,0 28,-18 112,-18 84,0" fill="#5eead4" stroke="#0f766e" stroke-width="1.4"/>
    <rect width="84" height="84" fill="#99f6e4" stroke="#0f766e" stroke-width="1.6"/>
    <!-- Highlighted single cell on front face -->
    <rect x="36" y="36" width="12" height="12" fill="#facc15" stroke="#ca8a04" stroke-width="1.2"/>
    <!-- 7x7 grid -->
    <g stroke="#0f766e" stroke-width="0.6" stroke-opacity="0.6">
      <line x1="12" y1="0" x2="12" y2="84"/><line x1="24" y1="0" x2="24" y2="84"/>
      <line x1="36" y1="0" x2="36" y2="84"/><line x1="48" y1="0" x2="48" y2="84"/>
      <line x1="60" y1="0" x2="60" y2="84"/><line x1="72" y1="0" x2="72" y2="84"/>
      <line x1="0" y1="12" x2="84" y2="12"/><line x1="0" y1="24" x2="84" y2="24"/>
      <line x1="0" y1="36" x2="84" y2="36"/><line x1="0" y1="48" x2="84" y2="48"/>
      <line x1="0" y1="60" x2="84" y2="60"/><line x1="0" y1="72" x2="84" y2="72"/>
    </g>
    <!-- Depth label -->
    <text x="72" y="-23" font-size="10" font-weight="700" fill="#0f766e">depth = 30</text>
  </g>
  <text x="914" y="256" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">7 × 7 × 30</text>
  <text x="914" y="274" text-anchor="middle" font-size="10" fill="#475569">S × S × (B×5 + C)</text>

  <!-- Arrow Tensor -> Post-process -->
  <line x1="974" y1="193" x2="1028" y2="193" stroke="#334155" stroke-width="1.8" marker-end="url(#arrow)"/>

  <!-- 5. Post-processing -->
  <g filter="url(#shadow)">
    <rect x="1032" y="138" width="128" height="48" rx="7" fill="#ffe4e6" stroke="#e11d48" stroke-width="1.5"/>
  </g>
  <text x="1096" y="158" text-anchor="middle" font-size="10.5" font-weight="700" fill="#9f1239">Class Score &amp; Filter</text>
  <text x="1096" y="174" text-anchor="middle" font-size="9" fill="#be123c">P(Cᵢ|Obj) × Conf</text>

  <line x1="1096" y1="186" x2="1096" y2="206" stroke="#334155" stroke-width="1.5" marker-end="url(#arrow)"/>

  <g filter="url(#shadow)">
    <rect x="1032" y="210" width="128" height="42" rx="7" fill="#ffe4e6" stroke="#e11d48" stroke-width="1.5"/>
  </g>
  <text x="1096" y="230" text-anchor="middle" font-size="10.5" font-weight="700" fill="#9f1239">NMS</text>
  <text x="1096" y="244" text-anchor="middle" font-size="9" fill="#be123c">Remove overlap (IoU)</text>

  <line x1="1096" y1="252" x2="1096" y2="270" stroke="#334155" stroke-width="1.5" marker-end="url(#arrow)"/>

  <g filter="url(#shadow)">
    <rect x="1032" y="274" width="128" height="38" rx="7" fill="#0f172a"/>
  </g>
  <text x="1096" y="297" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">Final Detections</text>

  <!-- Zoom-in dashed lines from highlighted cell to bottom detail box -->
  <line x1="902" y1="194" x2="902" y2="365" stroke="#ca8a04" stroke-width="1.5" stroke-dasharray="5 4"/>
  <circle cx="902" cy="194" r="3" fill="#ca8a04"/>
  <circle cx="902" cy="365" r="3.5" fill="#ca8a04"/>

  <!-- Bottom Detail Panel: Single Cell Breakdown (30 values) -->
  <rect x="24" y="366" width="1152" height="150" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="48" y="394" font-size="13" font-weight="700" fill="#0f172a">Inside One Grid Cell Vector — 30 Numbers</text>
  <text x="330" y="394" font-size="11.5" fill="#64748b">(B = 2 Bounding Boxes × 5 values + C = 20 Class Probabilities)</text>

  <!-- Box 1: 5 values -->
  <g transform="translate(48, 412)">
    <rect width="265" height="62" rx="8" fill="#fef3c7" stroke="#d97706" stroke-width="1.5"/>
    <text x="132" y="20" text-anchor="middle" font-size="11" font-weight="700" fill="#92400e">Bounding Box 1 (5 values)</text>
    <g font-size="11" font-weight="600" fill="#78350f" text-anchor="middle">
      <rect x="10" y="28" width="44" height="24" rx="4" fill="#fffbeb" stroke="#f59e0b"/><text x="32" y="44">x₁</text>
      <rect x="60" y="28" width="44" height="24" rx="4" fill="#fffbeb" stroke="#f59e0b"/><text x="82" y="44">y₁</text>
      <rect x="110" y="28" width="44" height="24" rx="4" fill="#fffbeb" stroke="#f59e0b"/><text x="132" y="44">w₁</text>
      <rect x="160" y="28" width="44" height="24" rx="4" fill="#fffbeb" stroke="#f59e0b"/><text x="182" y="44">h₁</text>
      <rect x="210" y="28" width="45" height="24" rx="4" fill="#fde68a" stroke="#d97706"/><text x="232.5" y="44">conf₁</text>
    </g>
  </g>

  <!-- Box 2: 5 values -->
  <g transform="translate(328, 412)">
    <rect width="265" height="62" rx="8" fill="#fef3c7" stroke="#d97706" stroke-width="1.5"/>
    <text x="132" y="20" text-anchor="middle" font-size="11" font-weight="700" fill="#92400e">Bounding Box 2 (5 values)</text>
    <g font-size="11" font-weight="600" fill="#78350f" text-anchor="middle">
      <rect x="10" y="28" width="44" height="24" rx="4" fill="#fffbeb" stroke="#f59e0b"/><text x="32" y="44">x₂</text>
      <rect x="60" y="28" width="44" height="24" rx="4" fill="#fffbeb" stroke="#f59e0b"/><text x="82" y="44">y₂</text>
      <rect x="110" y="28" width="44" height="24" rx="4" fill="#fffbeb" stroke="#f59e0b"/><text x="132" y="44">w₂</text>
      <rect x="160" y="28" width="44" height="24" rx="4" fill="#fffbeb" stroke="#f59e0b"/><text x="182" y="44">h₂</text>
      <rect x="210" y="28" width="45" height="24" rx="4" fill="#fde68a" stroke="#d97706"/><text x="232.5" y="44">conf₂</text>
    </g>
  </g>

  <!-- Class Probabilities: 20 values -->
  <g transform="translate(608, 412)">
    <rect width="544" height="62" rx="8" fill="#dcfce7" stroke="#16a34a" stroke-width="1.5"/>
    <text x="272" y="20" text-anchor="middle" font-size="11" font-weight="700" fill="#166534">Conditional Class Probabilities — P(Classᵢ | Object)  (C = 20 values)</text>
    <g font-size="10.5" font-weight="600" fill="#14532d" text-anchor="middle">
      <rect x="12" y="28" width="76" height="24" rx="4" fill="#f0fdf4" stroke="#4ade80"/><text x="50" y="44">P(C₁ | Obj)</text>
      <rect x="94" y="28" width="76" height="24" rx="4" fill="#f0fdf4" stroke="#4ade80"/><text x="132" y="44">P(C₂ | Obj)</text>
      <rect x="176" y="28" width="76" height="24" rx="4" fill="#f0fdf4" stroke="#4ade80"/><text x="214" y="44">P(C₃ | Obj)</text>
      <rect x="258" y="28" width="108" height="24" rx="4" fill="#bbf7d0" stroke="#22c55e"/><text x="312" y="44">. . .  20 classes  . . .</text>
      <rect x="372" y="28" width="80" height="24" rx="4" fill="#f0fdf4" stroke="#4ade80"/><text x="412" y="44">P(C₁₉ | Obj)</text>
      <rect x="458" y="28" width="76" height="24" rx="4" fill="#f0fdf4" stroke="#4ade80"/><text x="496" y="44">P(C₂₀ | Obj)</text>
    </g>
  </g>

  <!-- Key formula strip -->
  <text x="48" y="500" font-size="11.5" font-weight="600" fill="#334155">Confidence = P(Object) × IoU(pred, truth)</text>
  <text x="348" y="500" font-size="11.5" fill="#64748b">|</text>
  <text x="366" y="500" font-size="11.5" font-weight="600" fill="#334155">Class Score = P(Classᵢ | Object) × Confidence = P(Classᵢ) × IoU(pred, truth)</text>
  <text x="860" y="500" font-size="11.5" fill="#64748b">|</text>
  <text x="878" y="500" font-size="11.5" font-weight="600" fill="#334155">Loss: Weighted SSE (λcoord=5, λnoobj=0.5)</text>
</svg>
'''

with open("yolov1_architecture.svg", "w", encoding="utf-8") as f:
    f.write(svg_code)

print("Saved yolov1_architecture.svg successfully, size:", len(svg_code), "bytes")



