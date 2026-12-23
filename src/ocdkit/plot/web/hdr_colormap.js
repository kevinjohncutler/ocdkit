/*
 * HdrColormap — HDR-lifted image colormaps + a real-time WebGPU renderer.
 *
 * Two parts, sharing one validated lift (a JS port of
 * ocdkit.plot.hdr_cmap.make_hdr_cmap_lit / colormaps' `_liftToHdr`):
 *
 *   • generateImageCmapLutHdr(name, opts) → Float32Array(256*4) of LINEAR
 *     Display-P3 (1.0 = SDR white; >1.0 = HDR). A uniform Jz lift to the
 *     max-chroma "optimal" Jz for the target headroom + a single gamut-capped
 *     chroma scale. So the map gets brighter AND more vivid, never washed.
 *
 *   • HdrColormapRenderer — paints a scalar image through that LUT on a
 *     rgba16float / display-p3 / toneMapping:'extended' WebGPU canvas, so values
 *     >1.0 emit true HDR. Pair with HdrHeadroom and it drives the colormap peak
 *     to the live display headroom (never clipping). setHdr(false) → clean SDR.
 *
 *   const r = await HdrColormap.HdrColormapRenderer.create(canvas, { headroom });
 *   r.setImage(scalarFloat32, w, h);
 *   r.setColormap('viridis', { vmin: 0, vmax: 1 });
 *   r.setHdr(true);                         // false → unlifted SDR, no clip
 *
 * The renderer is engine-agnostic about WHERE the headroom comes from — a plain
 * browser falls back to a fixed multiple; a native webview can inject the real
 * value (see HdrHeadroom).
 */
(function (root, factory) {
  const mod = factory();
  if (typeof module === 'object' && module.exports) module.exports = mod;
  else root.HdrColormap = mod;
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const IMAGE_CMAP_LUT_SIZE = 256;
  const HDR_SDR_WHITE_NITS = 203.0;          // ITU-R BT.2408 reference white
  const HDR_PEAK_NITS_DEFAULT = 1600.0;      // Pro Display XDR peak

  // ── colormaps ────────────────────────────────────────────────────────────
  // The one table for figures and the viewer: evenly spaced colors, six hex digits each.
  // <colormaps> written by scripts/make_colormap_stops.py from the Python maps
  const PACKED_COLORMAPS = {
    viridis: '44015444025645045745055946075a46085c460a5d460b5e470d60470e6147106347116447136548146748166848176948186a481a6c481b6d481c6e481d6f481f70482071482173482374482475482576482677482878482979472a7a472c7a472d7b472e7c472f7d46307e46327e46337f463480453581453781453882443983443a83443b84433d84433e85423f854240864241864142874144874045884046883f47883f48893e49893e4a893e4c8a3d4d8a3d4e8a3c4f8a3c508b3b518b3b528b3a538b3a548c39558c39568c38588c38598c375a8c375b8d365c8d365d8d355e8d355f8d34608d34618d33628d33638d32648e32658e31668e31678e31688e30698e306a8e2f6b8e2f6c8e2e6d8e2e6e8e2e6f8e2d708e2d718e2c718e2c728e2c738e2b748e2b758e2a768e2a778e2a788e29798e297a8e297b8e287c8e287d8e277e8e277f8e27808e26818e26828e26828e25838e25848e25858e24868e24878e23888e23898e238a8d228b8d228c8d228d8d218e8d218f8d21908d21918c20928c20928c20938c1f948c1f958b1f968b1f978b1f988b1f998a1f9a8a1e9b8a1e9c891e9d891f9e891f9f881fa0881fa1881fa1871fa28720a38620a48621a58521a68522a78522a88423a98324aa8325ab8225ac8226ad8127ad8128ae8029af7f2ab07f2cb17e2db27d2eb37c2fb47c31b57b32b67a34b67935b77937b87838b9773aba763bbb753dbc743fbc7340bd7242be7144bf7046c06f48c16e4ac16d4cc26c4ec36b50c46a52c56954c56856c66758c7655ac8645cc8635ec96260ca6063cb5f65cb5e67cc5c69cd5b6ccd5a6ece5870cf5773d05675d05477d1537ad1517cd2507fd34e81d34d84d44b86d54989d5488bd6468ed64590d74393d74195d84098d83e9bd93c9dd93ba0da39a2da37a5db36a8db34aadc32addc30b0dd2fb2dd2db5de2bb8de29bade28bddf26c0df25c2df23c5e021c8e020cae11fcde11dd0e11cd2e21bd5e21ad8e219dae319dde318dfe318e2e418e5e419e7e419eae51aece51befe51cf1e51df4e61ef6e620f8e621fbe723fde725',
    magma: '00000401000501010601010802010902020b02020d03030f03031204041405041606051806051a07061c08071e0907200a08220b09240c09260d0a290e0b2b100b2d110c2f120d31130d34140e36150e38160f3b180f3d19103f1a10421c10441d11471e114920114b21114e22115024125325125527125829115a2a115c2c115f2d11612f116331116533106734106936106b38106c390f6e3b0f703d0f713f0f72400f74420f75440f764510774710784910784a10794c117a4e117b4f127b51127c52137c54137d56147d57157e59157e5a167e5c167f5d177f5f187f601880621980641a80651a80671b80681c816a1c816b1d816d1d816e1e81701f81721f817320817521817621817822817922827b23827c23827e24828025828125818326818426818627818827818928818b29818c29818e2a81902a81912b81932b80942c80962c80982d80992d809b2e7f9c2e7f9e2f7fa02f7fa1307ea3307ea5317ea6317da8327daa337dab337cad347cae347bb0357bb2357bb3367ab5367ab73779b83779ba3878bc3978bd3977bf3a77c03a76c23b75c43c75c53c74c73d73c83e73ca3e72cc3f71cd4071cf4070d0416fd2426fd3436ed5446dd6456cd8456cd9466bdb476adc4869de4968df4a68e04c67e24d66e34e65e44f64e55064e75263e85362e95462ea5661eb5760ec5860ed5a5fee5b5eef5d5ef05f5ef1605df2625df2645cf3655cf4675cf4695cf56b5cf66c5cf66e5cf7705cf7725cf8745cf8765cf9785df9795df97b5dfa7d5efa7f5efa815ffb835ffb8560fb8761fc8961fc8a62fc8c63fc8e64fc9065fd9266fd9467fd9668fd9869fd9a6afd9b6bfe9d6cfe9f6dfea16efea36ffea571fea772fea973feaa74feac76feae77feb078feb27afeb47bfeb67cfeb77efeb97ffebb81febd82febf84fec185fec287fec488fec68afec88cfeca8dfecc8ffecd90fecf92fed194fed395fed597fed799fed89afdda9cfddc9efddea0fde0a1fde2a3fde3a5fde5a7fde7a9fde9aafdebacfcecaefceeb0fcf0b2fcf2b4fcf4b6fcf6b8fcf7b9fcf9bbfcfbbdfcfdbf',
    plasma: '0d088710078813078916078a19068c1b068d1d068e20068f2206902406912605912805922a05932c05942e05952f059631059733059735049837049938049a3a049a3c049b3e049c3f049c41049d43039e44039e46039f48039f4903a04b03a14c02a14e02a25002a25102a35302a35502a45601a45801a45901a55b01a55c01a65e01a66001a66100a76300a76400a76600a76700a86900a86a00a86c00a86e00a86f00a87100a87201a87401a87501a87701a87801a87a02a87b02a87d03a87e03a88004a88104a78305a78405a78606a68707a68808a68a09a58b0aa58d0ba58e0ca48f0da4910ea3920fa39410a29511a19613a19814a099159f9a169f9c179e9d189d9e199da01a9ca11b9ba21d9aa31e9aa51f99a62098a72197a82296aa2395ab2494ac2694ad2793ae2892b02991b12a90b22b8fb32c8eb42e8db52f8cb6308bb7318ab83289ba3388bb3488bc3587bd3786be3885bf3984c03a83c13b82c23c81c33d80c43e7fc5407ec6417dc7427cc8437bc9447aca457acb4679cc4778cc4977cd4a76ce4b75cf4c74d04d73d14e72d24f71d35171d45270d5536fd5546ed6556dd7566cd8576bd9586ada5a6ada5b69db5c68dc5d67dd5e66de5f65de6164df6263e06363e16462e26561e26660e3685fe4695ee56a5de56b5de66c5ce76e5be76f5ae87059e97158e97257ea7457eb7556eb7655ec7754ed7953ed7a52ee7b51ef7c51ef7e50f07f4ff0804ef1814df1834cf2844bf3854bf3874af48849f48948f58b47f58c46f68d45f68f44f79044f79143f79342f89441f89540f9973ff9983ef99a3efa9b3dfa9c3cfa9e3bfb9f3afba139fba238fca338fca537fca636fca835fca934fdab33fdac33fdae32fdaf31fdb130fdb22ffdb42ffdb52efeb72dfeb82cfeba2cfebb2bfebd2afebe2afec029fdc229fdc328fdc527fdc627fdc827fdca26fdcb26fccd25fcce25fcd025fcd225fbd324fbd524fbd724fad824fada24f9dc24f9dd25f8df25f8e125f7e225f7e425f6e626f6e826f5e926f5eb27f4ed27f3ee27f3f027f2f227f1f426f1f525f0f724f0f921',
    inferno: '00000401000501010601010802010a02020c02020e03021004031204031405041706041907051b08051d09061f0a07220b07240c08260d08290e092b10092d110a30120a32140b34150b37160b39180c3c190c3e1b0c411c0c431e0c451f0c48210c4a230c4c240c4f260c51280b53290b552b0b572d0b592f0a5b310a5c320a5e340a5f3609613809623909633b09643d09653e0966400a67420a68440a68450a69470b6a490b6a4a0c6b4c0c6b4d0d6c4f0d6c510e6c520e6d540f6d550f6d57106e59106e5a116e5c126e5d126e5f136e61136e62146e64156e65156e67166e69166e6a176e6c186e6d186e6f196e71196e721a6e741a6e751b6e771c6d781c6d7a1d6d7c1d6d7d1e6d7f1e6c801f6c82206c84206b85216b87216b88226a8a226a8c23698d23698f24699025689225689326679526679727669827669a28659b29649d29649f2a63a02a63a22b62a32c61a52c60a62d60a82e5fa92e5eab2f5ead305dae305cb0315bb1325ab3325ab43359b63458b73557b93556ba3655bc3754bd3853bf3952c03a51c13a50c33b4fc43c4ec63d4dc73e4cc83f4bca404acb4149cc4248ce4347cf4446d04545d24644d34743d44842d54a41d74b3fd84c3ed94d3dda4e3cdb503bdd513ade5238df5337e05536e15635e25734e35933e45a31e55c30e65d2fe75e2ee8602de9612bea632aeb6429eb6628ec6726ed6925ee6a24ef6c23ef6e21f06f20f1711ff1731df2741cf3761bf37819f47918f57b17f57d15f67e14f68013f78212f78410f8850ff8870ef8890cf98b0bf98c0af98e09fa9008fa9207fa9407fb9606fb9706fb9906fb9b06fb9d07fc9f07fca108fca309fca50afca60cfca80dfcaa0ffcac11fcae12fcb014fcb216fcb418fbb61afbb81dfbba1ffbbc21fbbe23fac026fac228fac42afac62df9c72ff9c932f9cb35f8cd37f8cf3af7d13df7d340f6d543f6d746f5d949f5db4cf4dd4ff4df53f4e156f3e35af3e55df2e661f2e865f2ea69f1ec6df1ed71f1ef75f1f179f2f27df2f482f3f586f3f68af4f88ef5f992f6fa96f8fb9af9fc9dfafda1fcffa4',
    cividis: '00224e00234f00245100255300255400265600275800285900285b00295d002a5f002a61002b62002c64002c66002d68002e6a002e6c002f6d00306f0030700031700031710132710533710833700c34700f357012357014367016377018376f1a386f1c396f1e3a6f203a6f213b6e233c6e243c6e263d6e273e6e293f6e2a3f6d2b406d2d416d2e416d2f426d31436d32436d33446d34456c35456c36466c38476c39486c3a486c3b496c3c4a6c3d4a6c3e4b6c3f4c6c404c6c414d6c424e6c434e6c444f6c45506c46516c47516c48526c49536c4a536c4b546c4c556c4d556c4e566c4f576c50576c51586d52596d535a6d545a6d555b6d555c6d565c6d575d6d585e6d595e6e5a5f6e5b606e5c616e5d616e5e626e5e636f5f636f60646f61656f62656f636670646770656870656870666970676a71686a71696b716a6c716b6d726c6d726c6e726d6f726e6f736f70737071737172747272747273747374757474757575757676767777767777777878777979777a7a787b7a787c7b787d7c787e7c787e7d787f7e78807f78817f788280798381798482798582798683798784788885788985788a86788b87788c88788d88788e89788f8a78908b78918b78928c78928d78938e78948e77958f779690779791779892779992779a93769b94769c95769d95769e96769f9775a09875a19975a29975a39a74a49b74a59c74a69c74a79d73a89e73a99f73aaa073aba072aca172ada272aea371afa471b0a571b1a570b3a670b4a76fb5a86fb6a96fb7a96eb8aa6eb9ab6dbaac6dbbad6dbcae6cbdae6cbeaf6bbfb06bc0b16ac1b26ac2b369c3b369c4b468c5b568c6b667c7b767c8b866c9b965cbb965ccba64cdbb63cebc63cfbd62d0be62d1bf61d2c060d3c05fd4c15fd5c25ed6c35dd7c45cd9c55cdac65bdbc75adcc859ddc858dec958dfca57e0cb56e1cc55e2cd54e4ce53e5cf52e6d051e7d150e8d24fe9d34eead34cebd44bedd54aeed649efd748f0d846f1d945f2da44f3db42f5dc41f6dd3ff7de3ef8df3cf9e03afbe138fce236fde334fee434fee535fee636fee838',
    turbo: '30123b32154333184a341b51351e5836215f37246638276d392a733a2d793b2f803c32863d358b3e38913f3b973f3e9c4040a24143a74146ac4249b1424bb5434eba4451bf4454c34456c74559cb455ccf455ed34661d64664da4666dd4669e0466be3476ee64771e94773eb4776ee4778f0477bf2467df44680f64682f84685fa4687fb458afc458cfd448ffe4391fe4294ff4196ff4099ff3e9bfe3d9efe3ba0fd3aa3fc38a5fb37a8fa35abf833adf731aff52fb2f42eb4f22cb7f02ab9ee28bceb27bee925c0e723c3e422c5e220c7df1fc9dd1ecbda1ccdd81bd0d51ad2d21ad4d019d5cd18d7ca18d9c818dbc518ddc218dec018e0bd19e2bb19e3b91ae4b61ce6b41de7b21fe9af20eaac22ebaa25eca727eea42aefa12cf09e2ff19b32f29835f39438f4913cf58e3ff68a43f78746f8844af8804ef97d52fa7a55fa7659fb735dfc6f61fc6c65fd6969fd666dfe6271fe5f75fe5c79fe597dff5680ff5384ff5188ff4e8bff4b8fff4992ff4796fe4499fe429cfe409ffd3fa1fd3da4fc3ca7fc3aa9fb39acfb38affa37b1f936b4f836b7f735b9f635bcf534bef434c1f334c3f134c6f034c8ef34cbed34cdec34d0ea34d2e935d4e735d7e535d9e436dbe236dde037dfdf37e1dd37e3db38e5d938e7d739e9d539ebd339ecd13aeecf3aefcd3af1cb3af2c93af4c73af5c53af6c33af7c13af8be39f9bc39faba39fbb838fbb637fcb336fcb136fdae35fdac34fea933fea732fea431fea130fe9e2ffe9b2dfe992cfe962bfe932afe9029fd8d27fd8a26fc8725fc8423fb8122fb7e21fa7b1ff9781ef9751df8721cf76f1af66c19f56918f46617f36315f26014f15d13f05b12ef5811ed5510ec530feb500eea4e0de84b0ce7490ce5470be4450ae2430ae14109df3f08dd3d08dc3b07da3907d83706d63506d43305d23105d02f05ce2d04cc2b04ca2a04c82803c52603c32503c12302be2102bc2002b91e02b71d02b41b01b21a01af1801ac1701a91601a71401a41301a112019e10019b0f01980e01950d01920b018e0a018b09028808028507028106027e05027a0403',
    gist_ncar: '000080000777000f6d001664001d5a002451002c4800333e003a3500422b00492200501900580f005f06005816005127004b37004448003d59003669002f7a00298b00229b001bac0014bc000ecd0007de0000ee000eff001cff002aff0038ff0047ff0055ff0063ff0071ff007fff008dff009bff00a9ff00b8ff00c0ff00c6ff00caff00ceff00d3ff00d7ff00dcff00e0ff00e5ff00e9ff00edff00f2ff00f6f800fbf200ffeb00ffe500fede00fed800fdd100fdcb00fcc400fcbd00fbb700fbb000faaa00faa300fa9d00fa9200fa8800fa7d00fb7300fb6800fc5e00fc5400fd4900fd3f00fd3400fe2a00fe1f06ff150dff0b13fb0019f70020f40026f0002dec0033e80039e50040e10046dd004cd90053d60059d20060ce0066d10068d5006ad8006cdb006ede0070e20072e50074e80076eb0078ef007af2007cf5007ef80480fc0884ff0c89ff108dff1492ff1896ff1c9bff209fff24a4ff28a9ff2cadff30b2ff34b6ff38bbff3cbfff38c4ff34c8ff30cdff2cd2ff28d6ff24dbff20dfff1ce4ff18e8ff14edff10f1ff0cf6fd08fafa04fff800fff500fff300fff000ffee00ffeb00ffe900ffe600ffe400ffe100ffdf00ffdc00ffda00ffd801ffd502ffd303ffd004ffce05ffcb06ffc908ffc609ffc40affc10bffbf0cffbc0dffba0effb20dffaa0cffa10bff990aff9109ff8908ff8107ff7807ff7006ff6805ff6004ff5803ff5002ff4701ff4300ff3e00ff3900ff3400ff3000ff2b00ff2600ff2100ff1d00ff1800ff1300ff0e00ff0a00ff0512ff0023ff0035ff0047ff0058ff006aff007cff008eff009fff00b1ff00c3ff00d5ff00e6ff00f8f803fcf107ffea0affe40effdd11ffd615ffcf18ffc81cffc11fffba22ffb326ffac29ffa62dff9f33fea439fdaa3ffbb044fab64af9bc50f8c256f7c85cf5ce62f4d468f3da6ef2e074f1e67aefeb80eeec84efed89efee8df0ee92f1ef97f1f09bf2f0a0f2f1a5f3f2a9f4f3aef4f3b3f5f4b7f5f5bcf6f5c0f7f6c5f7f7caf8f8cef9f8d3f9f9d8fafadcfafae1fbfbe5fcfceafcfdeffdfdf3fdfef8fe',
    hot: '0b00000d00001000001200001500001800001a00001d00002000002200002500002700002a00002d00002f00003200003500003700003a00003c00003f00004200004400004700004a00004c00004f00005100005400005700005900005c00005f00006100006400006600006900006c00006e00007100007400007600007900007b00007e00008100008300008600008900008b00008e00009000009300009600009800009b00009e0000a00000a30000a50000a80000ab0000ad0000b00000b30000b50000b80000ba0000bd0000c00000c20000c50000c80000ca0000cd0000cf0000d20000d50000d70000da0000dd0000df0000e20000e40000e70000ea0000ec0000ef0000f20000f40000f70000f90000fc0000ff0000ff0200ff0500ff0800ff0a00ff0d00ff1000ff1200ff1500ff1700ff1a00ff1d00ff1f00ff2200ff2500ff2700ff2a00ff2c00ff2f00ff3200ff3400ff3700ff3a00ff3c00ff3f00ff4100ff4400ff4700ff4900ff4c00ff4f00ff5100ff5400ff5600ff5900ff5c00ff5e00ff6100ff6400ff6600ff6900ff6b00ff6e00ff7100ff7300ff7600ff7900ff7b00ff7e00ff8000ff8300ff8600ff8800ff8b00ff8e00ff9000ff9300ff9500ff9800ff9b00ff9d00ffa000ffa200ffa500ffa800ffaa00ffad00ffb000ffb200ffb500ffb700ffba00ffbd00ffbf00ffc200ffc500ffc700ffca00ffcc00ffcf00ffd200ffd400ffd700ffda00ffdc00ffdf00ffe100ffe400ffe700ffe900ffec00ffef00fff100fff400fff600fff900fffc00fffe00ffff03ffff07ffff0bffff0fffff13ffff17ffff1bffff1fffff22ffff26ffff2affff2effff32ffff36ffff3affff3effff42ffff46ffff4affff4effff52ffff56ffff5affff5effff61ffff65ffff69ffff6dffff71ffff75ffff79ffff7dffff81ffff85ffff89ffff8dffff91ffff95ffff99ffff9dffffa0ffffa4ffffa8ffffacffffb0ffffb4ffffb8ffffbcffffc0ffffc4ffffc8ffffccffffd0ffffd4ffffd8ffffdcffffdfffffe3ffffe7ffffebffffeffffff3fffff7fffffbffffff',
  };
  // </colormaps>
  const COLORMAP_STOPS = {};           // name -> ['#rrggbb', ...]
  Object.keys(PACKED_COLORMAPS).forEach(function (name) {
    COLORMAP_STOPS[name] = PACKED_COLORMAPS[name].match(/.{6}/g).map(function (hex) { return '#' + hex; });
  });

  function hexToRgb(hex) {
    const v = String(hex).replace('#', '');
    if (v.length !== 6) return [0, 0, 0];
    return [parseInt(v.slice(0, 2), 16), parseInt(v.slice(2, 4), 16), parseInt(v.slice(4, 6), 16)];
  }
  function interpolateStops(stops, t) {
    if (!stops || !stops.length) return [0, 0, 0];
    if (stops.length === 1) return hexToRgb(stops[0]);
    const c = Math.min(Math.max(t, 0), 0.999999) * (stops.length - 1);
    const i = Math.floor(c), f = c - i;
    const a = hexToRgb(stops[i]), b = hexToRgb(stops[Math.min(i + 1, stops.length - 1)]);
    return [Math.round(a[0] + (b[0] - a[0]) * f), Math.round(a[1] + (b[1] - a[1]) * f), Math.round(a[2] + (b[2] - a[2]) * f)];
  }

  // ── colour math (JzAzBz / PQ / P3) — verbatim from hdr_cmap.py ────────────
  const _PQ_M1 = 0.1593017578125, _PQ_M2 = 134.034375;
  const _PQ_C1 = 0.8359375, _PQ_C2 = 18.8515625, _PQ_C3 = 18.6875;
  const _JZ_B = 1.15, _JZ_G = 0.66, _JZ_D = -0.56, _JZ_D0 = 1.6295499532821566e-11;
  const _XYZ_TO_LMS = [0.41478972, 0.579999, 0.0146480, -0.20151000, 1.120649, 0.0531008, -0.01660080, 0.264800, 0.6684799];
  const _LMS_TO_XYZ = [1.9242264358, -1.0047923126, 0.0376514040, 0.3503167621, 0.7264811939, -0.0653844229, -0.0909828110, -0.3127282905, 1.5227665613];
  const _LMS_TO_IAB = [0.5, 0.5, 0.0, 3.524000, -4.066708, 0.542708, 0.199076, 1.096799, -1.295875];
  const _IAB_TO_LMS = [1.0, 0.1386050432715393, 0.05804731615611882, 1.0, -0.13860504327153927, -0.05804731615611891, 1.0, -0.09601924202631895, -0.811891896056039];
  const _P3_FROM_XYZ = [2.4934969119, -0.9313836179, -0.4027107845, -0.8294889696, 1.7626640603, 0.0236246858, 0.0358458302, -0.0761723893, 0.9568845240];
  const _XYZ_FROM_SRGB = [0.4123907993, 0.3575843394, 0.1804807884, 0.2126390059, 0.7151686788, 0.0721923154, 0.0193308187, 0.1191947798, 0.9505321522];

  function _mv(M, v) {
    return [M[0] * v[0] + M[1] * v[1] + M[2] * v[2], M[3] * v[0] + M[4] * v[1] + M[5] * v[2], M[6] * v[0] + M[7] * v[1] + M[8] * v[2]];
  }
  function _pqForward(x) { x = Math.max(x, 0); const xp = Math.pow(x / 10000, _PQ_M1); return Math.pow((_PQ_C1 + _PQ_C2 * xp) / (1 + _PQ_C3 * xp), _PQ_M2); }
  function _pqInverse(x) { x = Math.max(x, 0); const xp = Math.pow(x, 1 / _PQ_M2); const num = Math.max(xp - _PQ_C1, 0); const den = _PQ_C2 - _PQ_C3 * xp; if (den <= 0) return 0; return 10000 * Math.pow(num / den, 1 / _PQ_M1); }
  function _srgbToLinear(c) { return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); }
  function _xyzToJzazbz(XYZ) {
    const X = XYZ[0], Y = XYZ[1], Z = XYZ[2];
    const Xp = _JZ_B * X - (_JZ_B - 1) * Z, Yp = _JZ_G * Y - (_JZ_G - 1) * X;
    const LMSp = _mv(_XYZ_TO_LMS, [Xp, Yp, Z]).map(_pqForward);
    const IAB = _mv(_LMS_TO_IAB, LMSp), Iz = IAB[0];
    return [(1 + _JZ_D) * Iz / (1 + _JZ_D * Iz) - _JZ_D0, IAB[1], IAB[2]];
  }
  function _jzazbzToXyz(Jab) {
    const Jz = Jab[0], Iz = (Jz + _JZ_D0) / (1 + _JZ_D - _JZ_D * (Jz + _JZ_D0));
    const LMS = _mv(_IAB_TO_LMS, [Iz, Jab[1], Jab[2]]).map(_pqInverse);
    const XYZm = _mv(_LMS_TO_XYZ, LMS), Xp = XYZm[0], Yp = XYZm[1], Z = XYZm[2];
    const X = (Xp + (_JZ_B - 1) * Z) / _JZ_B, Y = (Yp + (_JZ_G - 1) * X) / _JZ_G;
    return [X, Y, Z];
  }
  function _maxChromaP3(Jz, hzRad, peakMult) {
    const cosH = Math.cos(hzRad), sinH = Math.sin(hzRad);
    let lo = 0, hi = 0.5; const eps = 1e-4, maxVal = peakMult + eps;
    for (let k = 0; k < 24; k += 1) {
      const mid = 0.5 * (lo + hi);
      const rgb = _mv(_P3_FROM_XYZ, _jzazbzToXyz([Jz, mid * cosH, mid * sinH]));
      const inG = rgb[0] >= -eps * HDR_SDR_WHITE_NITS && rgb[0] <= maxVal * HDR_SDR_WHITE_NITS
        && rgb[1] >= -eps * HDR_SDR_WHITE_NITS && rgb[1] <= maxVal * HDR_SDR_WHITE_NITS
        && rgb[2] >= -eps * HDR_SDR_WHITE_NITS && rgb[2] <= maxVal * HDR_SDR_WHITE_NITS;
      if (inG) lo = mid; else hi = mid;
    }
    return lo;
  }

  // ── the lift ─────────────────────────────────────────────────────────────
  const _stopsCache = {};
  function _cmapStopsJab(cmapName) {
    if (_stopsCache[cmapName]) return _stopsCache[cmapName];
    const N = IMAGE_CMAP_LUT_SIZE, stops = COLORMAP_STOPS[cmapName];
    const Jz = new Float64Array(N), Cz = new Float64Array(N), hz = new Float64Array(N);
    for (let i = 0; i < N; i += 1) {
      const t = i / (N - 1);
      let rgb;
      if (stops) rgb = interpolateStops(stops, t);
      else { const v = Math.round(t * 255); rgb = [v, v, v]; }   // grayscale fallback
      const lin = [_srgbToLinear(rgb[0] / 255), _srgbToLinear(rgb[1] / 255), _srgbToLinear(rgb[2] / 255)];
      const XYZ = _mv(_XYZ_FROM_SRGB, lin).map((v) => v * HDR_SDR_WHITE_NITS);
      const jab = _xyzToJzazbz(XYZ);
      Jz[i] = jab[0]; Cz[i] = Math.hypot(jab[1], jab[2]); hz[i] = Math.atan2(jab[2], jab[1]);
    }
    let sdrJzMax = 0; for (let i = 0; i < N; i += 1) if (Jz[i] > sdrJzMax) sdrJzMax = Jz[i];
    const out = { N, Jz, Cz, hz, sdrJzMax };
    _stopsCache[cmapName] = out;
    return out;
  }

  // Uniform Jz scale + single gamut-capped chroma scale (the original _liftToHdr).
  function _liftToHdr(s, hdrJz, peakMult) {
    const jzScale = (s.sdrJzMax > 1e-3) ? (hdrJz / s.sdrJzMax) : 1.0;
    let safeScale = Infinity;
    for (let i = 0; i < s.N; i += 1) {
      if (s.Cz[i] < 1e-3) continue;
      const sc = (_maxChromaP3(s.Jz[i] * jzScale, s.hz[i], peakMult) * 0.95) / s.Cz[i];
      if (sc < safeScale) safeScale = sc;
    }
    if (!isFinite(safeScale) || safeScale < 0.1) safeScale = 1.0;
    return { jzScale, safeScale };
  }

  // Max-chroma "optimal" Jz for a headroom: the lightness where the P3-at-headroom
  // gamut admits the most chroma (most saturated). Headroom-only; cached.
  const _optimalJzCache = {};
  function computeOptimalHdrJz(opts) {
    opts = opts || {};
    const peakMult = (opts.peakNits || HDR_PEAK_NITS_DEFAULT) / HDR_SDR_WHITE_NITS;
    const key = Math.round(peakMult * 1000);
    if (_optimalJzCache[key] != null) return _optimalJzCache[key];
    let bestJz = 0.155, bestCz = 0;
    for (let jz = 0.05; jz < 0.55; jz += 0.005) {
      let minCz = Infinity;
      for (let hd = 0; hd < 360; hd += 15) {
        const cz = _maxChromaP3(jz, hd * Math.PI / 180, peakMult);
        if (cz < minCz) minCz = cz;
      }
      if (minCz > bestCz) { bestCz = minCz; bestJz = jz; }
    }
    _optimalJzCache[key] = bestJz;
    return bestJz;
  }

  function hdrCmapStats(cmapName, opts) {
    opts = opts || {};
    const s = _cmapStopsJab(cmapName);
    const peakMult = (opts.peakNits || HDR_PEAK_NITS_DEFAULT) / HDR_SDR_WHITE_NITS;
    const hdrJz = opts.lift === false ? null
      : (opts.auto ? computeOptimalHdrJz(opts) : (opts.hdrJz || 0.30));
    const jzScale = (hdrJz == null) ? 1.0 : ((s.sdrJzMax > 1e-3) ? hdrJz / s.sdrJzMax : 1.0);
    const safeScale = (hdrJz == null) ? 1.0 : _liftToHdr(s, hdrJz, peakMult).safeScale;
    let peakY = 0;
    for (let i = 0; i < s.N; i += 1) {
      const cz = s.Cz[i] * safeScale;
      const Y = _jzazbzToXyz([s.Jz[i] * jzScale, cz * Math.cos(s.hz[i]), cz * Math.sin(s.hz[i])])[1];
      if (Y > peakY) peakY = Y;
    }
    return { hdrJz, safeScale, headroom: peakMult, peakNits: peakY };
  }

  // → Float32Array(256*4) LINEAR Display-P3 (1.0 = SDR white; >1 = HDR).
  function generateImageCmapLutHdr(cmapName, opts) {
    opts = opts || {};
    const N = IMAGE_CMAP_LUT_SIZE, s = _cmapStopsJab(cmapName);
    const peakMult = (opts.peakNits || HDR_PEAK_NITS_DEFAULT) / HDR_SDR_WHITE_NITS;
    let jzScale = 1.0, safeScale = 1.0;
    if (opts.lift !== false) {
      const hdrJz = (opts.auto === false && opts.hdrJz != null) ? opts.hdrJz : computeOptimalHdrJz(opts);
      const L = _liftToHdr(s, hdrJz, peakMult);
      jzScale = L.jzScale; safeScale = L.safeScale;
    }
    const out = new Float32Array(N * 4);
    for (let i = 0; i < N; i += 1) {
      const cz = s.Cz[i] * safeScale;
      const p3 = _mv(_P3_FROM_XYZ, _jzazbzToXyz([s.Jz[i] * jzScale, cz * Math.cos(s.hz[i]), cz * Math.sin(s.hz[i])]));
      const o = i * 4;
      out[o] = Math.max(p3[0], 0) / HDR_SDR_WHITE_NITS;
      out[o + 1] = Math.max(p3[1], 0) / HDR_SDR_WHITE_NITS;
      out[o + 2] = Math.max(p3[2], 0) / HDR_SDR_WHITE_NITS;
      out[o + 3] = 1.0;
    }
    return out;
  }

  // Brightest channel of a linear LUT (multiple of SDR white).
  function lutPeak(lut) {
    let m = 0;
    for (let i = 0; i < lut.length; i += 4) m = Math.max(m, lut[i], lut[i + 1], lut[i + 2]);
    return m;
  }

  // HDR LUT whose brightest channel is exactly `headroom * gain` (x SDR white).
  // The perceptual lift alone stops well short of its target (measured 40-54% of
  // the headroom at gain 1, never reaching it even at gain 2), so a gain of 1
  // left the display's top range unused and no gain ever clipped. Here the lift
  // is computed at the headroom (fixing the colormap's shape) and then scaled
  // linearly, which keeps every hue and saturation: gain 1 touches the display
  // limit exactly, gain > 1 exceeds it (clips), gain < 1 is dimmer.
  function hdrLutForHeadroom(cmapName, headroom, gain) {
    const lut = generateImageCmapLutHdr(cmapName, { auto: true, peakNits: headroom * HDR_SDR_WHITE_NITS });
    const m = lutPeak(lut);
    if (m > 0) {
      const k = (headroom * (gain > 0 ? gain : 1)) / m;
      for (let i = 0; i < lut.length; i += 4) { lut[i] *= k; lut[i + 1] *= k; lut[i + 2] *= k; }
    }
    return lut;
  }

  // Transparent low end: alpha per LUT entry = rescale(lightness)^gamma, where
  // lightness is the HSV value (max channel) of the display-encoded SDR colormap,
  // so the colormap's dark end fades to transparent. Same ramp as
  // ocdkit.wgpu.lines._transparent_lut. Computed from the unlifted colormap, so it
  // is identical with HDR on or off (the HDR lift changes brightness, not alpha).
  function transparentAlpha(cmapName, gamma) {
    const g = gamma > 0 ? gamma : 0.5;
    const sdr = generateImageCmapLutHdr(cmapName, { lift: false });     // linear P3 <= 1
    const enc = function (c) { c = Math.max(0, Math.min(1, c)); return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055; };
    const n = sdr.length / 4, v = new Float32Array(n);
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n; i += 1) {
      v[i] = enc(Math.max(sdr[4 * i], sdr[4 * i + 1], sdr[4 * i + 2]));
      if (v[i] < lo) lo = v[i]; if (v[i] > hi) hi = v[i];
    }
    const out = new Float32Array(n), span = hi > lo ? hi - lo : 1;
    for (let i = 0; i < n; i += 1) out[i] = Math.pow((v[i] - lo) / span, g);
    return out;
  }

  // On a light backdrop (the viewer's light theme) a colormap is drawn reversed,
  // with its opacity from the value: entry i takes the color of entry N-1-i and
  // the alpha t_i * alpha_i (t_i = i / (N-1)). Over the backdrop that is
  // lut(1-t) * a + backdrop * (1-a): dense, bright material comes out dark and
  // opaque and empty space stays clear. The 3D shaders' imagePixel does the same
  // per sample. Any RGBA LUT works (float or uint8): the scale does not matter.
  function onLightLut(lut) {
    const n = lut.length / 4, out = new lut.constructor(lut.length);
    const round = !(lut instanceof Float32Array || lut instanceof Float64Array);
    for (let i = 0; i < n; i += 1) {
      const j = n - 1 - i, t = n > 1 ? i / (n - 1) : 1, a = t * lut[4 * i + 3];
      out[4 * i] = lut[4 * j]; out[4 * i + 1] = lut[4 * j + 1]; out[4 * i + 2] = lut[4 * j + 2];
      out[4 * i + 3] = round ? Math.round(a) : a;
    }
    return out;
  }

  // Gamma-encoded uint8 SDR colormap LUT (256*4 RGBA, Display-P3 transfer) — the
  // unlifted colormap for the WebGL2 SDR backend, matching the WebGPU colours at
  // SDR brightness (same lift source). Written directly to a display-p3 canvas.
  function sdrLutU8(cmapName) {
    const lin = generateImageCmapLutHdr(cmapName, { lift: false });   // linear P3 <=1
    const out = new Uint8Array(IMAGE_CMAP_LUT_SIZE * 4);
    const enc = function (c) { c = Math.max(0, Math.min(1, c)); const e = c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055; return Math.round(e * 255); };
    for (let i = 0; i < lin.length; i += 4) { out[i] = enc(lin[i]); out[i + 1] = enc(lin[i + 1]); out[i + 2] = enc(lin[i + 2]); out[i + 3] = 255; }
    return out;
  }

  // ── WebGPU renderer ──────────────────────────────────────────────────────
  const MAX_SDR_REGIONS = 32;
  let _devicePromise = null;
  function getDevice() {
    if (!_devicePromise) {
      _devicePromise = (async () => {
        if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('WebGPU unavailable');
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) throw new Error('no WebGPU adapter');
        const dev = await adapter.requestDevice();
        if (dev.addEventListener) dev.addEventListener('uncapturederror', (e) => {
          try { console.error('[HdrColormap] WebGPU:', e.error && e.error.message); } catch (_) { /* ignore */ }
        });
        return dev;
      })();
    }
    return _devicePromise;
  }

  // Pre-warm the ONE shared device at module load so the first GPU tile/image
  // doesn't pay cold adapter+device init on its paint path (which shows as a
  // blank canvas for a beat). Now that every ocdkit WebGPU path awaits THIS
  // singleton (colormap tiles, HDR images, linked layers), warming it here is
  // contention-free — there is no second concurrent requestDevice to serialise
  // against. Fire-and-forget; overlaps with the rest of page/script parse.
  try {
    if (typeof navigator !== 'undefined' && navigator.gpu) getDevice().catch(function () {});
  } catch (e) { /* no WebGPU → WebGL2 fallback, nothing to warm */ }

  // Draws the image as a quad in image-pixel space, transformed by a 3x3 matrix
  // (image-px → clip) — the SAME convention the viewer's vertex shader uses, so
  // a host can feed its pan/zoom matrix straight in. m0/m1/m2 are the columns
  // (w ignored), avoiding mat3x3f uniform-stride pitfalls. The colormap LUT is
  // linear (1.0 = SDR white); the shader gamma-encodes for the display-p3 canvas,
  // and toneMapping:'extended' lets >1 emit true HDR. The scalar image is sampled
  // with textureLoad (no float-filtering feature needed).
  const SHADER = `
  struct U { m0: vec4f, m1: vec4f, m2: vec4f, imgSize: vec2f, vmin: f32, vmax: f32, count: f32, gamma: f32, invert: f32, nSdr: f32 };
  @group(0) @binding(0) var<uniform> u: U;
  @group(0) @binding(1) var<storage, read> lut: array<vec4f>;
  @group(0) @binding(2) var img: texture_2d<f32>;
  @group(0) @binding(3) var<storage, read> sdrLut: array<vec4f>;      // the unlifted colormap
  @group(0) @binding(4) var<storage, read> sdrRegions: array<vec4f>;  // per region: (x0, y0, x1, y1), (radius, fade, 0, 0); device px
  // signed distance to a rounded rectangle (negative inside)
  fn rrDist(p: vec2f, r: vec4f, rad: f32) -> f32 {
    let c = 0.5 * (r.xy + r.zw);
    let q = abs(p - c) - 0.5 * (r.zw - r.xy) + vec2f(rad);
    return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - rad;
  }
  struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
  fn l2g(c: f32) -> f32 { let x = max(c, 0.0); if (x <= 0.0031308) { return 12.92 * x; } return 1.055 * pow(x, 1.0 / 2.4) - 0.055; }
  @vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
    var corners = array<vec2f, 4>(vec2f(0, 0), vec2f(1, 0), vec2f(0, 1), vec2f(1, 1));
    let c = corners[i];
    let M = mat3x3f(u.m0.xyz, u.m1.xyz, u.m2.xyz);
    let clip = M * vec3f(c * u.imgSize, 1.0);
    var o: VOut;
    o.pos = vec4f(clip.xy, 0.0, 1.0);
    o.uv = c;
    return o;
  }
  @fragment fn fs(in: VOut) -> @location(0) vec4f {
    let px = clamp(vec2i(in.uv * u.imgSize), vec2i(0), vec2i(u.imgSize) - vec2i(1));
    let val = textureLoad(img, px, 0).r;
    var t0 = clamp((val - u.vmin) / max(u.vmax - u.vmin, 1e-9), 0.0, 1.0);
    if (u.invert > 0.5) { t0 = 1.0 - t0; }             // inverted display (dark objects bright)
    let t = pow(t0, u.gamma);
    let idx = min(u32(t * (u.count - 1.0) + 0.5), u32(u.count) - 1u);
    var cc = lut[idx];
    // Standard range under the host's glass panels: the system glass blurs what
    // is behind it and only then clips it to SDR white, so an HDR image under it
    // bleeds bright into dark detail (dark cells read light). Inside the regions
    // the image is the unlifted colormap, faded in over fade px from the edge.
    let n = u32(u.nSdr);
    if (n > 0u) {
      var cover = 0.0;
      for (var i = 0u; i < n; i = i + 1u) {
        let g = sdrRegions[2u * i + 1u];
        let d = rrDist(in.pos.xy, sdrRegions[2u * i], g.x);
        cover = max(cover, smoothstep(0.0, max(g.y, 1.0), -d));
      }
      if (cover > 0.0) { cc = mix(cc, sdrLut[idx], cover); }
    }
    // premultiplied (the canvas is alphaMode 'premultiplied'); a = 1 unless the
    // transparent-low-end option is on
    return vec4f(vec3f(l2g(cc.r), l2g(cc.g), l2g(cc.b)) * cc.a, cc.a);
  }`;

  class HdrColormapRenderer {
    // Async because it needs a GPUDevice. opts: { device?, headroom?, hdr=true }.
    static async create(canvas, opts) {
      const r = new HdrColormapRenderer();
      await r._init(canvas, opts || {});
      return r;
    }

    async _init(canvas, opts) {
      this.canvas = canvas;
      this.device = opts.device || await getDevice();
      this.ctx = canvas.getContext('webgpu');
      this._hdr = opts.hdr !== false;
      this._cmap = 'viridis';
      this._vmin = 0; this._vmax = 1;
      this._w = 0; this._h = 0;
      this._cw = 0; this._ch = 0;
      this._raf = 0;
      this.headroom = opts.headroom || null;             // HdrHeadroom instance or null
      this._headroomVal = this.headroom ? this.headroom.value : (opts.headroomValue || 4.0);
      this._configure();

      const mod = this.device.createShaderModule({ code: SHADER });
      // Explicit layout: r32float is 'unfilterable-float' — the 'auto' layout
      // would infer a filterable 'float' sample type, which is invalid for it
      // (async validation error → black canvas, no thrown exception).
      this._bgl = this.device.createBindGroupLayout({
        entries: [
          // uniform holds the transform (vertex) + range/imgSize (both stages)
          { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
          { binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
          { binding: 4, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        ],
      });
      this.pipeline = this.device.createRenderPipeline({
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this._bgl] }),
        vertex: { module: mod, entryPoint: 'vs' },
        fragment: { module: mod, entryPoint: 'fs', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-strip' },
      });
      this._matrix = null;     // image-px → clip mat3 (col-major 9); null = fit/fill
      this._gamma = 1.0;
      this.backend = 'webgpu'; this.hdr = true;
      this.uBuf = this.device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.lutBuf = this.device.createBuffer({ size: IMAGE_CMAP_LUT_SIZE * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      this.sdrLutBuf = this.device.createBuffer({ size: IMAGE_CMAP_LUT_SIZE * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      this.sdrRegionBuf = this.device.createBuffer({ size: MAX_SDR_REGIONS * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      this._sdrRegions = [];
      this._mkImageTex(1, 1);
      this._uploadLut();

      if (this.headroom) {
        this._unsub = this.headroom.onChange((v) => { this._headroomVal = v; this._uploadLut(); this.requestRedraw(); });
      }
      // Redraw when the canvas gets/changes its layout size (its backing store
      // tracks CSS px); also covers the load-time race before layout settles.
      if (typeof ResizeObserver !== 'undefined') {
        this._ro = new ResizeObserver(() => this.requestRedraw());
        this._ro.observe(this.canvas);
      }
    }

    _configure() {
      const base = { device: this.device, format: 'rgba16float', colorSpace: 'display-p3', alphaMode: 'premultiplied' };
      try { this.ctx.configure(Object.assign({}, base, { toneMapping: { mode: this._hdr ? 'extended' : 'standard' } })); }
      catch (e) { this.ctx.configure(base); }
    }

    _mkImageTex(w, h) {
      if (this.imgTex) this.imgTex.destroy();
      this.imgTex = this.device.createTexture({
        size: [w, h], format: 'r32float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      this._bind = this.device.createBindGroup({
        layout: this._bgl,
        entries: [
          { binding: 0, resource: { buffer: this.uBuf } },
          { binding: 1, resource: { buffer: this.lutBuf } },
          { binding: 2, resource: this.imgTex.createView() },
          { binding: 3, resource: { buffer: this.sdrLutBuf } },
          { binding: 4, resource: { buffer: this.sdrRegionBuf } },
        ],
      });
    }

    // data: Float32Array scalar field, length w*h (row-major, row 0 = top).
    setImage(data, w, h) {
      const f = (data instanceof Float32Array) ? data : Float32Array.from(data);
      if (w !== this._w || h !== this._h) { this._w = w; this._h = h; this._mkImageTex(w, h); }
      // r32float requires bytesPerRow a multiple of 256; w*4 may not be, so pad.
      const bpr = Math.ceil((w * 4) / 256) * 256;
      if (bpr === w * 4) {
        this.device.queue.writeTexture({ texture: this.imgTex }, f, { bytesPerRow: bpr, rowsPerImage: h }, [w, h]);
      } else {
        const padded = new Float32Array((bpr / 4) * h);
        for (let y = 0; y < h; y += 1) padded.set(f.subarray(y * w, y * w + w), y * (bpr / 4));
        this.device.queue.writeTexture({ texture: this.imgTex }, padded, { bytesPerRow: bpr, rowsPerImage: h }, [w, h]);
      }
      this.requestRedraw();
    }

    setRange(vmin, vmax) { this._vmin = vmin; this._vmax = vmax; this.requestRedraw(); }

    setInvert(on) { this._invert = !!on; this.requestRedraw(); }

    // Column-major 3x3 (image-px → clip), e.g. the viewer's computeWebglMatrix
    // output, so the HDR layer tracks pan/zoom exactly. null → fit-to-canvas.
    setTransform(mat3col9) { this._matrix = mat3col9 || null; this.requestRedraw(); }
    setGamma(g) { this._gamma = g || 1.0; this.requestRedraw(); }

    // Fill the canvas, image row 0 at top (used when no transform is set).
    _fillMatrix() { const W = this._w || 1, H = this._h || 1; return [2 / W, 0, 0, 0, -2 / H, 0, -1, 1, 1]; }

    setColormap(name, opts) {
      this._cmap = name;
      if (opts && opts.vmin != null) this._vmin = opts.vmin;
      if (opts && opts.vmax != null) this._vmax = opts.vmax;
      this._uploadLut();
      this.requestRedraw();
    }

    // HDR off → unlifted SDR LUT (values <=1), so standard tone-mapping renders
    // clean SDR instead of hard-clipping the lifted >1 stops to white.
    setHdr(on) { this._hdr = !!on; this._configure(); this._uploadLut(); this.requestRedraw(); }

    setHeadroom(mult) { this._headroomVal = mult; this._uploadLut(); this.requestRedraw(); }

    // Transparent low end: the colormap's alpha follows its lightness.
    setTransparent(on) { this._transparent = !!on; this._uploadLut(); this.requestRedraw(); }

    // A light backdrop (onLightLut): reversed colormap, opacity from the value,
    // and never the HDR lift (it brightens the end that is now the clear one).
    setOnLight(on) { on = !!on; if (on === !!this._onLight) return; this._onLight = on; this._uploadLut(); this.requestRedraw(); }

    // Manual HDR gain — scales the lift's peak target (× the live headroom). 1 =
    // the auto/adaptive behavior; <1 dimmer, >1 brighter (clamped by the display).
    setGain(g) { this._gain = g > 0 ? g : 1; this._uploadLut(); this.requestRedraw(); }

    // Regions drawn in standard range while HDR is on: rounded rectangles
    // [{ x0, y0, x1, y1, r, fade }] in CSS px of the canvas (the host's glass
    // panels; see the shader), standard range from fade px inside the edge
    // (HDR at the edge itself). At most MAX_SDR_REGIONS; an empty list turns it off.
    setSdrRegions(list) {
      const regions = (list || []).slice(0, MAX_SDR_REGIONS);
      const key = JSON.stringify(regions);
      if (key === this._sdrKey) return;
      this._sdrKey = key; this._sdrRegions = regions;
      this.requestRedraw();
    }

    _uploadLut() {
      let lut = (this._hdr && !this._onLight)
        ? hdrLutForHeadroom(this._cmap, this._headroomVal, this._gain || 1)
        : generateImageCmapLutHdr(this._cmap, { lift: false });
      this._lutPeak = lutPeak(lut);                      // brightest channel (x SDR white)
      if (this._transparent) {
        const a = transparentAlpha(this._cmap);
        for (let i = 0; i < a.length; i += 1) lut[4 * i + 3] = a[i];
      }
      if (this._onLight) lut = onLightLut(lut);
      this.device.queue.writeBuffer(this.lutBuf, 0, lut);
      // the same colormap unlifted, for the standard-range regions
      let sdr = generateImageCmapLutHdr(this._cmap, { lift: false });
      if (this._transparent) {
        const a = transparentAlpha(this._cmap);
        for (let i = 0; i < a.length; i += 1) sdr[4 * i + 3] = a[i];
      }
      if (this._onLight) sdr = onLightLut(sdr);
      this.device.queue.writeBuffer(this.sdrLutBuf, 0, sdr);
    }

    requestRedraw() { if (!this._raf && typeof requestAnimationFrame !== 'undefined') this._raf = requestAnimationFrame(() => this._render()); }

    _render() {
      this._raf = 0;
      this._renders = (this._renders || 0) + 1;
      if (!this._w) return;
      const dpr = (typeof window !== 'undefined' && window.devicePixelRatio) || 1;
      const cw = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
      const ch = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
      if (cw !== this._cw || ch !== this._ch) { this._cw = cw; this._ch = ch; this.canvas.width = cw; this.canvas.height = ch; this._configure(); }
      const M = this._matrix || this._fillMatrix();   // columns (w padding ignored)
      const u = new Float32Array(20);
      u[0] = M[0]; u[1] = M[1]; u[2] = M[2];
      u[4] = M[3]; u[5] = M[4]; u[6] = M[5];
      u[8] = M[6]; u[9] = M[7]; u[10] = M[8];
      u[12] = this._w; u[13] = this._h; u[14] = this._vmin; u[15] = this._vmax; u[16] = IMAGE_CMAP_LUT_SIZE; u[17] = this._gamma; u[18] = this._invert ? 1 : 0;
      const regions = (this._hdr && !this._onLight) ? this._sdrRegions : [];
      u[19] = regions.length;
      this.device.queue.writeBuffer(this.uBuf, 0, u);
      if (regions.length) {
        const r = new Float32Array(regions.length * 8);
        regions.forEach((g, i) => {
          r.set([g.x0 * dpr, g.y0 * dpr, g.x1 * dpr, g.y1 * dpr, (g.r || 0) * dpr, (g.fade || 0.5) * dpr, 0, 0], i * 8);
        });
        this.device.queue.writeBuffer(this.sdrRegionBuf, 0, r);
      }
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginRenderPass({ colorAttachments: [{ view: this.ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }] });
      pass.setPipeline(this.pipeline); pass.setBindGroup(0, this._bind); pass.draw(4); pass.end();
      this.device.queue.submit([enc.finish()]);
    }

    destroy() { if (this._unsub) this._unsub(); if (this.imgTex) this.imgTex.destroy(); }
  }

  return {
    IMAGE_CMAP_LUT_SIZE, HDR_SDR_WHITE_NITS, HDR_PEAK_NITS_DEFAULT, COLORMAP_STOPS,
    generateImageCmapLutHdr, computeOptimalHdrJz, hdrCmapStats, sdrLutU8, lutPeak, hdrLutForHeadroom, transparentAlpha, onLightLut,
    getDevice, HdrColormapRenderer,
  };
}));
