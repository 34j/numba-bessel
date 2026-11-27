import cmath
import math

import numpy as np

J, Y, I, K = 0, 1, 2, 3  # noqa: E741 (Bessel family I)
OK, OUT_OF_DOMAIN, NUMERICAL_FAILURE, RANGE_ERROR, SINGULAR = range(5)
_MIN_SUBNORMAL = 2.0**-1074
_MAX_FLOAT = 1.7976931348623157e308
_NAN = complex(math.nan, math.nan)
_ZERO = complex(0.0, 0.0)
_TERMS = 48
_EULER = 0.5772156649015329
_LN2_HI = 0.6931471805599453
_LN2_LO = 2.3190468138462996e-17
_PI_HI = math.pi
_PI_LO = 1.2246467991473532e-16
_PI2_HI = 1.5707963267948966
_PI2_LO = 6.123233995736766e-17
_TWOPI_0 = math.tau
_TWOPI_1 = 2.4492935982947064e-16
_TWOPI_2 = -5.989539619436679e-33
_TWOPI_3 = 2.2249084417267306e-49
_C2M23_HI = 0.6299605249474366
_C2M23_LO = -1.2949666876502535e-17
_C2P13_HI = 1.2599210498948732
_C2P13_LO = -2.589933375300507e-17
_SQRT2_2_HI = 0.7071067811865476
_SQRT2_2_LO = -4.833646656726457e-17
_SQRT3_2_HI = 0.8660254037844386
_SQRT3_2_LO = 5.0175421109034514e-17
_AI_C1_HI = 0.3550280538878172
_AI_C1_LO = 2.05233632436212e-17
_AI_C2_HI = 0.2588194037928068
_AI_C2_LO = -2.522243111610832e-17

# ζ(m)/m, m=2,...,53, rounded from high precision. The remaining
# log-gamma tail on |mu| <= 1/2 is below binary64 rounding error.
_ZETA = (
    0.8224670334241132,
    0.40068563438653143,
    0.27058080842778454,
    0.20738555102867398,
    0.1695571769974082,
    0.1440498967688461,
    0.12550966952474304,
    0.11133426586956469,
    0.1000994575127818,
    0.09095401714582904,
    0.083353840546109,
    0.0769325164113522,
    0.07143294629536133,
    0.06666870588242046,
    0.06250095514121304,
    0.058823978658684585,
    0.055555767627403614,
    0.05263167937961666,
    0.05000004769810169,
    0.047619070330142226,
    0.04545455629320467,
    0.04347826605304026,
    0.04166666915034121,
    0.04000000119214014,
    0.03846153903467518,
    0.037037037312989324,
    0.035714285847333355,
    0.034482758684919304,
    0.03333333336437758,
    0.03225806453115042,
    0.03125000000727597,
    0.030303030306558044,
    0.029411764707594344,
    0.02857142857226011,
    0.027777777778181998,
    0.027027027027223673,
    0.02631578947377995,
    0.025641025641072283,
    0.025000000000022737,
    0.024390243902450117,
    0.023809523809529224,
    0.023255813953491015,
    0.02272727272727402,
    0.022222222222222855,
    0.021739130434782917,
    0.021276595744681003,
    0.02083333333333341,
    0.02040816326530616,
    0.020000000000000018,
    0.019607843137254912,
    0.019230769230769235,
    0.01886792452830189,
)

_U_FLAT = (
    1.0,
    -0.20833333333333334,
    0.125,
    0.3342013888888889,
    -0.4010416666666667,
    0.0703125,
    -1.0258125964506173,
    1.8464626736111112,
    -0.8912109375,
    0.0732421875,
    4.669584423426247,
    -11.207002616222994,
    8.78912353515625,
    -2.3640869140625,
    0.112152099609375,
    -28.212072558200244,
    84.63621767460073,
    -91.81824154324002,
    42.53499874538846,
    -7.368794359479632,
    0.22710800170898438,
    212.57013003921713,
    -765.2524681411817,
    1059.9904525279999,
    -699.5796273761325,
    218.1905117442116,
    -26.491430486951554,
    0.5725014209747314,
    -1919.457662318407,
    8061.722181737309,
    -13586.550006434138,
    11655.393336864534,
    -5305.646978613403,
    1200.9029132163525,
    -108.09091978839466,
    1.7277275025844574,
    20204.29133096615,
    -96980.59838863752,
    192547.00123253153,
    -203400.17728041555,
    122200.46498301746,
    -41192.65496889755,
    7109.514302489364,
    -493.915304773088,
    6.074042001273483,
    -242919.18790055133,
    1311763.6146629772,
    -2998015.9185381066,
    3763271.297656404,
    -2813563.226586534,
    1268365.2733216248,
    -331645.1724845636,
    45218.76898136273,
    -2499.8304818112097,
    24.380529699556064,
    3284469.853072038,
    -19706819.118432228,
    50952602.49266464,
    -74105148.21153265,
    66344512.27472903,
    -37567176.66076335,
    13288767.166421818,
    -2785618.1280864547,
    308186.4046126624,
    -13886.08975371704,
    110.01714026924674,
    -49329253.66450996,
    325573074.18576574,
    -939462359.6815784,
    1553596899.57058,
    -1621080552.1083372,
    1106842816.8230145,
    -495889784.2750303,
    142062907.7975331,
    -24474062.72573873,
    2243768.1779224495,
    -84005.43360302408,
    551.3358961220206,
    814789096.1183121,
    -5866481492.051847,
    18688207509.295826,
    -34632043388.158775,
    41280185579.753975,
    -33026599749.800724,
    17954213731.1556,
    -6563293792.619285,
    1559279864.8792574,
    -225105661.88941526,
    17395107.553978164,
    -549842.3275722887,
    3038.090510922384,
    -14679261247.695616,
    114498237732.0258,
    -399096175224.4665,
    819218669548.5773,
    -1098375156081.2233,
    1008158106865.3821,
    -645364869245.3765,
    287900649906.1506,
    -87867072178.02327,
    17634730606.83497,
    -2167164983.223795,
    143157876.71888897,
    -3871833.442572613,
    18257.755474293175,
    286464035717.679,
    -2406297900028.504,
    9109341185239.898,
    -20516899410934.438,
    30565125519935.32,
    -31667088584785.16,
    23348364044581.84,
    -12320491305598.287,
    4612725780849.132,
    -1196552880196.1816,
    205914503232.41,
    -21822927757.529224,
    1247009293.5127103,
    -29188388.122220814,
    118838.42625678325,
    -6019723417234.006,
    54177510755106.05,
    -221349638702525.2,
    542739664987659.75,
    -889496939881026.5,
    1026955196082762.5,
    -857461032982895.0,
    523054882578444.6,
    -232604831188939.94,
    74373122908679.14,
    -16634824724892.48,
    2485000928034.0854,
    -229619372968.24646,
    11465754899.448236,
    -234557963.52225152,
    832859.3040162893,
    135522158703093.69,
    -1301012723549699.5,
    5705782159023671.0,
    -1.5129826322457682e16,
    2.705471130619708e16,
    -3.4447226006485144e16,
    3.213827526858624e16,
    -2.2268225133911144e16,
    1.1486706978449752e16,
    -4379325838364015.5,
    1212675804250347.5,
    -236652530451649.25,
    31007436472896.46,
    -2521558474912.8545,
    110997405139.17902,
    -2001646928.1917763,
    6252951.493434797,
)
_U_OFFSETS = (
    0,
    1,
    3,
    6,
    10,
    15,
    21,
    28,
    36,
    45,
    55,
    66,
    78,
    91,
    105,
    120,
    136,
    153,
)
_AIRY_A = (
    1.0,
    0.06944444444444445,
    0.037133487654320986,
    0.03799305912780064,
    0.05764919041266972,
    0.11609906402551541,
    0.2915913992307505,
    0.8776669695100169,
    3.079453030173167,
    12.341573332345238,
    55.62278536591708,
    278.46508077760257,
    1533.1694320127956,
    9207.206599726414,
)
_AB_TAYLOR = (
    5.239876104489049e-12,
    2.798105999338228e-11,
    3.7238034463444955e-11,
    -1.0154647136771473e-10,
    -5.377694451615979e-10,
    -7.088934443851515e-10,
    1.926640904977819e-09,
    1.0086470236538468e-08,
    1.3117001514284344e-08,
    -3.551662329903236e-08,
    -1.8282849503530237e-07,
    -2.3288740817602857e-07,
    6.283287926118145e-07,
    3.149058476155677e-06,
    3.875233119897875e-06,
    -1.0429604367829555e-05,
    -4.988652219516832e-05,
    -5.766301847639425e-05,
    0.0001540027672092351,
    0.0006728876062209396,
    0.0007064172724196895,
    -0.001463707463503145,
    -0.0044444444444444444,
    -4.058892805911123e-11,
    -1.9999003684120806e-10,
    -2.447964386029089e-10,
    6.140745321836141e-10,
    2.9693492425525878e-09,
    3.559851252489475e-09,
    -8.780199900386041e-09,
    -4.140882323128209e-08,
    -4.82684925932411e-08,
    1.1634435490271425e-07,
    5.299063850667288e-07,
    5.934375076425787e-07,
    -1.3836191775567954e-06,
    -5.982906208067452e-06,
    -6.300269515351112e-06,
    1.39301300186933e-05,
    5.530219219546458e-05,
    5.240810645254742e-05,
    -0.00010447400839117945,
    -0.00035133514343855664,
    -0.0002698633097062688,
    0.00036866079061430036,
    0.000693735541354589,
    3.8222920378669454e-10,
    1.754981572669086e-09,
    1.9969465687608446e-09,
    -4.637864994442435e-09,
    -2.0728767737587458e-08,
    -2.2901873608242244e-08,
    5.17396005810132e-08,
    2.232474877452152e-07,
    2.3720529926670604e-07,
    -5.162569836022061e-07,
    -2.122998106107412e-06,
    -2.13651511424133e-06,
    4.408130461471804e-06,
    1.690616194689103e-05,
    1.5692340623662483e-05,
    -2.9785770300621436e-05,
    -0.00010223189316621075,
    -8.29962966448374e-05,
    0.0001352584774946463,
    0.0003769634577988866,
    0.00023412119028737725,
    -0.0002478905546632297,
    -0.00035421197145774384,
    -4.361979937618807e-09,
    -1.879530047118576e-08,
    -2.0031362740868735e-08,
    4.3386285194114935e-08,
    1.807894552300876e-07,
    1.8578505255512122e-07,
    -3.881101392148049e-07,
    -1.548736242399588e-06,
    -1.517452046676504e-06,
    3.020676237692007e-06,
    1.1371828516705663e-05,
    1.0438723491294786e-05,
    -1.941464811203355e-05,
    -6.726972387938975e-05,
    -5.6144471539415204e-05,
    9.413748372963242e-05,
    0.00028668640832097385,
    0.00020513591169330641,
    -0.0002867322745502106,
    -0.000690089505855048,
    -0.0003648293707682717,
    0.0003214041908081626,
    0.0003781941992017729,
    5.947932972497452e-08,
    2.4188218622581627e-07,
    2.429018097874688e-07,
    -4.937527335733416e-07,
    -1.9312841609483167e-06,
    -1.8593422649530314e-06,
    3.6203270420387076e-06,
    1.347231940257589e-05,
    1.2281047860783746e-05,
    -2.259135714484177e-05,
    -7.867521313344515e-05,
    -6.661454892721447e-05,
    0.00011324042441836278,
    0.00035928055401491583,
    0.00027356734379850643,
    -0.00041320906099652087,
    -0.0011369660848608658,
    -0.0007313706893972169,
    0.0009029459284293985,
    0.0019267713497801526,
    0.0008946910769987336,
    -0.0006825453596393978,
    -0.0006911413972882942,
    -9.559549234820434e-07,
    -3.686225573398159e-06,
    -3.5052321607772613e-06,
    6.723080465824066e-06,
    2.4821626240847324e-05,
    2.2519837399686867e-05,
    -4.1139619424357544e-05,
    -0.00014372272623730368,
    -0.00012275813852335326,
    0.0002104085095244595,
    0.0006834130161931236,
    0.0005384177006631623,
    -0.0008455350944664972,
    -0.0024818327268185704,
    -0.0017431643937939284,
    0.0024059483126929377,
    0.006061734974952475,
    0.003556632576962944,
    -0.003956173790785092,
    -0.007623342558365193,
    -0.0031755765666574352,
    0.002152397982609086,
    0.0019282196424877571,
    -2.359116503069766e-12,
    -3.265236544299043e-12,
    9.478653314909358e-12,
    5.243688219975838e-11,
    7.230799600507963e-11,
    -2.1163703685703503e-10,
    -1.1660522462464008e-09,
    -1.5987607555792104e-09,
    4.74028674970674e-09,
    2.5953663677903904e-08,
    3.5246007722679215e-08,
    -1.0686924823038649e-07,
    -5.790288733920437e-07,
    -7.726359892556074e-07,
    2.446810161235558e-06,
    1.301640251645854e-05,
    1.676987092017009e-05,
    -5.844357254566871e-05,
    -0.0003020604489992245,
    -0.0003642848652199096,
    0.0016256871626835734,
    0.008888888888888889,
    0.01799887214135533,
    1.7946616754605774e-11,
    2.3032399617512805e-11,
    -6.054688418021458e-11,
    -3.0842939730776673e-10,
    -3.906379392645171e-10,
    1.0179836640230936e-09,
    5.1050724825074205e-09,
    6.352526287338621e-09,
    -1.6368639044946662e-08,
    -8.034135711311055e-08,
    -9.75225044185279e-08,
    2.475276240814876e-07,
    1.177585527022616e-06,
    1.3772001697435935e-06,
    -3.4226070875631647e-06,
    -1.5505462076725412e-05,
    -1.706623532653438e-05,
    4.105607390988507e-05,
    0.0001709853491354951,
    0.00016909214802859955,
    -0.00038209541455316257,
    -0.0013940630797773656,
    -0.0014928295321342917,
    -1.5868495535973561e-10,
    -1.892328497692444e-10,
    4.61043781602351e-10,
    2.1698556404223533e-09,
    2.5314518709133383e-09,
    -6.0496501488122395e-09,
    -2.7744005279993813e-08,
    -3.145390470240481e-08,
    7.327622788610793e-08,
    3.2459404774100087e-07,
    3.539399027900928e-07,
    -7.959885276841314e-07,
    -3.3580620423380642e-06,
    -3.462160597161703e-06,
    7.391268540511436e-06,
    2.896876883978441e-05,
    2.73771217485569e-05,
    -5.3684001061355786e-05,
    -0.00018614830193107676,
    -0.00015149350089082805,
    0.0002528601609445752,
    0.0007110486511670867,
    0.0005522130767212928,
    1.7035057999149978e-09,
    1.9023269668366284e-09,
    -4.324343436849961e-09,
    -1.8970882163522407e-08,
    -2.058119024160453e-08,
    4.550430493169972e-08,
    1.9295507274489268e-07,
    2.0167782852227562e-07,
    -4.2998890758259197e-07,
    -1.7433352247630096e-06,
    -1.7335316097374034e-06,
    3.516683894185763e-06,
    1.3401022917758555e-05,
    1.2422076374150894e-05,
    -2.344029827994472e-05,
    -8.152159978433748e-05,
    -6.794157763223269e-05,
    0.00011422583074440973,
    0.00034254908369517226,
    0.00023883462252518139,
    -0.00032567548332630984,
    -0.0007585627165879864,
    -0.0004746177965599598,
    -2.19461451717027e-08,
    -2.3089923952311316e-08,
    4.927120872644186e-08,
    2.0287756396323417e-07,
    2.0617990105972662e-07,
    -4.2499449686479555e-07,
    -1.680406438110384e-06,
    -1.6338956400859472e-06,
    3.220058855381876e-06,
    1.207572708727041e-05,
    1.1074795701311619e-05,
    -2.0540810079508346e-05,
    -7.16692413737656e-05,
    -6.060634755949935e-05,
    0.00010304984879059064,
    0.00032382750320639957,
    0.00024269364604130234,
    -0.00036032038325291895,
    -0.0009587743002762746,
    -0.0005890313899276609,
    0.0006891731366198855,
    0.00138546904223724,
    0.0007364658105725784,
    3.3464452136764345e-07,
    3.3337435182826707e-07,
    -6.713222017933507e-07,
    -2.6089980116322076e-06,
    -2.498523531664022e-06,
    4.832664929071924e-06,
    1.79376287947596e-05,
    1.6341178768339973e-05,
    -3.0011773737039006e-05,
    -0.00010496507357457789,
    -8.956832491764203e-05,
    0.00015348884290142592,
    0.0004954387743999454,
    0.0003864677336641332,
    -0.000600515900568091,
    -0.0017280200415008586,
    -0.0011814966487037912,
    0.0015801250275318574,
    0.0037986118830443897,
    0.002097452329734909,
    -0.0021686133637856216,
    -0.003863781194200254,
    -0.001801821919638857,
    -5.9643123900763635e-06,
    -5.64947445812941e-06,
    1.0784589624636756e-05,
    3.974387707241087e-05,
    3.6041743154019763e-05,
    -6.577205549672048e-05,
    -0.00023044235533266588,
    -0.00019784262236262806,
    0.00034087385464895653,
    0.0011192667409761611,
    0.0008949314358558153,
    -0.0014288282009237107,
    -0.004301596523566893,
    -0.003122228879217648,
    0.004481565249116604,
    0.011930634443673163,
    0.007524315810360065,
    -0.009195660988759005,
    -0.02024034311911864,
    -0.010191709495545095,
    0.009497999876391426,
    0.015276738425581263,
    0.006385858912120457,
)
_AB_STRIDE = 23


def _native_offset(first):
    return first


def _split_offset(first):
    if isinstance(first, (int, np.integer)) and not isinstance(first, bool):
        val = int(first)
        if 0 <= val < (1 << 64):
            return np.int64(val >> 32), np.int64(val & 0xFFFFFFFF)
    return np.int64(-1), np.int64(0)


def _register_offset(overload, types):
    @overload(_native_offset)
    def type_offset(first):
        if isinstance(first, (types.Integer, types.Omitted)):
            return lambda first: first
        return lambda first: -1  # noqa: ARG005 (overload signature must match)

    @overload(_split_offset)
    def type_split_offset(first):
        if isinstance(first, types.Omitted):
            return lambda first: (np.int64(0), np.int64(0))  # noqa: ARG005
        if isinstance(first, types.Integer):
            if first.signed:
                return lambda first: (
                    (np.int64(-1), np.int64(0))
                    if first < 0
                    else (
                        np.int64(np.int64(first) >> 32),
                        np.int64(np.int64(first) & 0xFFFFFFFF),
                    )
                )
            return lambda first: (
                np.int64(np.uint64(first) >> np.uint64(32)),
                np.int64(np.uint64(first) & np.uint64(0xFFFFFFFF)),
            )
        return lambda first: (np.int64(-1), np.int64(0))  # noqa: ARG005


def _build(compile_fn):
    """Bind the same Python bodies to CPU or CUDA device dispatchers."""

    @compile_fn
    def gamma_parts(mu):
        t = mu * mu
        even = 0.0
        odd = 0.0
        for i in range(50, -1, -2):
            even = _ZETA[i] + t * even
            odd = _ZETA[i + 1] + t * odd
        return -t * even, _EULER + t * odd

    @compile_fn
    def atanhc(t):
        if abs(t) >= 0.125:
            return (math.log1p(t) - math.log1p(-t)) / (2.0 * t)
        q = t * t
        a = 0.0
        for k in range(8, 0, -1):
            a = 1.0 / (2 * k + 1) + q * a
        return 1.0 + q * a

    @compile_fn
    def sinhc(z):
        if abs(z.real) + abs(z.imag) <= 0.5:
            q = z * z
            s = 1.0 + 0.0j
            for k in range(8, 0, -1):
                s = 1.0 + q * s / ((2 * k) * (2 * k + 1))
            return s
        x, y = z.real, z.imag
        return complex(math.sinh(x) * math.cos(y), math.cosh(x) * math.sin(y)) / z

    @compile_fn
    def phase(mu, j, s):
        angle = s * (math.pi / 2) * mu
        c, d = math.cos(angle), math.sin(angle)
        q = j % 4
        if q == 1:
            return complex(-s * d, s * c)
        if q == 2:
            return complex(-c, -d)
        if q == 3:
            return complex(s * d, -s * c)
        return complex(c, d)

    @compile_fn
    def full_phase(mu, j, s):
        if mu == 0.5:
            c, d = 0.0, float(s)
        else:
            angle = s * math.pi * mu
            c, d = math.cos(angle), math.sin(angle)
        if j % 2:
            c, d = -c, -d
        return complex(c, d)

    @compile_fn
    def two_sum(a, b):
        s = a + b
        v = s - a
        return s, (a - (s - v)) + (b - v)

    @compile_fn
    def two_prod(a, b):
        p = a * b
        ca = 134217729.0 * a
        cb = 134217729.0 * b
        ah = ca - (ca - a)
        bh = cb - (cb - b)
        al = a - ah
        bl = b - bh
        return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl

    @compile_fn
    def dd_add(ah, al, bh, bl):
        sh, sl = two_sum(ah, bh)
        th, tl = two_sum(al, bl)
        sl += th
        sh, sl = two_sum(sh, sl)
        sl += tl
        return two_sum(sh, sl)

    @compile_fn
    def dd_mul(ah, al, bh, bl):
        ph, pl = two_prod(ah, bh)
        pl += ah * bl + al * bh
        return two_sum(ph, pl)

    @compile_fn
    def dd_div(ah, al, bh, bl):
        q1 = ah / bh
        ph, pl = dd_mul(q1, 0.0, bh, bl)
        rh, rl = dd_add(ah, al, -ph, -pl)
        q2 = (rh + rl) / bh
        return two_sum(q1, q2)

    @compile_fn
    def dd_sqrt(ah, al):
        if ah <= 0.0:
            return 0.0, 0.0
        m, e = math.frexp(ah)
        sl = math.ldexp(al, -e)
        if e % 2 != 0:
            m *= 2.0
            sl *= 2.0
            e -= 1
        x = math.sqrt(m)
        ph, pl = two_prod(x, x)
        rh, rl = dd_add(m, sl, -ph, -pl)
        yh, yl = two_sum(x, (rh + rl) / (2.0 * x))
        half_e = e // 2
        return math.ldexp(yh, half_e), math.ldexp(yl, half_e)

    @compile_fn
    def dd_exp(ah, al):
        k = round(ah / _LN2_HI)
        kh, kl = dd_mul(float(k), 0.0, _LN2_HI, _LN2_LO)
        rh, rl = dd_add(ah, al, -kh, -kl)
        rh *= 0.0625
        rl *= 0.0625
        sh, sl = 1.0, 0.0
        th, tl = 1.0, 0.0
        for m in range(1, 16):
            th, tl = dd_mul(th, tl, rh, rl)
            th, tl = dd_div(th, tl, float(m), 0.0)
            sh, sl = dd_add(sh, sl, th, tl)
        for _ in range(4):
            sh, sl = dd_mul(sh, sl, sh, sl)
        ki = int(k)
        return math.ldexp(sh, ki), math.ldexp(sl, ki)

    @compile_fn
    def dd_log(ah, al):
        m, e = math.frexp(ah)
        ml = math.ldexp(al, -e)
        y = math.log(m)
        eh, el = dd_exp(-y, 0.0)
        ph, pl = dd_mul(m, ml, eh, el)
        dh, dl = dd_add(ph, pl, -1.0, 0.0)
        d2h, d2l = dd_mul(dh, dl, dh, dl)
        lh, ll = dd_add(dh, dl, -0.5 * d2h, -0.5 * d2l)
        lh, ll = dd_add(y, 0.0, lh, ll)
        kh, kl = dd_mul(float(e), 0.0, _LN2_HI, _LN2_LO)
        return dd_add(lh, ll, kh, kl)

    @compile_fn
    def dd_atan_unit(ah, al):
        # 0 <= a <= 1
        for _ in range(3):
            a2h, a2l = dd_mul(ah, al, ah, al)
            s1h, s1l = dd_add(1.0, 0.0, a2h, a2l)
            sh, sl = dd_sqrt(s1h, s1l)
            dh, dl = dd_add(1.0, 0.0, sh, sl)
            ah, al = dd_div(ah, al, dh, dl)
        a2h, a2l = dd_mul(ah, al, ah, al)
        sh, sl = ah, al
        th, tl = ah, al
        for m in range(1, 17):
            th, tl = dd_mul(th, tl, -a2h, -a2l)
            qh, ql = dd_div(th, tl, float(2 * m + 1), 0.0)
            sh, sl = dd_add(sh, sl, qh, ql)
        return sh * 8.0, sl * 8.0

    @compile_fn
    def dd_atan2(yh, yl, xh, xl):
        axh, axl = (-xh, -xl) if xh < 0.0 else (xh, xl)
        ayh, ayl = (-yh, -yl) if yh < 0.0 else (yh, yl)
        if axh == 0.0 and ayh == 0.0:
            return 0.0, 0.0
        if axh >= ayh:
            qh, ql = dd_div(ayh, ayl, axh, axl)
            th, tl = dd_atan_unit(qh, ql)
        else:
            qh, ql = dd_div(axh, axl, ayh, ayl)
            ph, pl = dd_atan_unit(qh, ql)
            th, tl = dd_add(_PI2_HI, _PI2_LO, -ph, -pl)
        if xh < 0.0:
            th, tl = dd_add(_PI_HI, _PI_LO, -th, -tl)
        if yh < 0.0:
            th, tl = -th, -tl
        return th, tl

    @compile_fn
    def dd_sincos_reduced(yh, yl):
        k = math.floor(yh / _TWOPI_0 + 0.5)
        p0h, p0l = two_prod(k, _TWOPI_0)
        p1h, p1l = two_prod(k, _TWOPI_1)
        p2h, p2l = two_prod(k, _TWOPI_2)
        p3 = k * _TWOPI_3
        rh, rl = dd_add(yh, yl, -p0h, -p0l)
        rh, rl = dd_add(rh, rl, -p1h, -p1l)
        rh, rl = dd_add(rh, rl, -p2h, -p2l)
        rh, rl = dd_add(rh, rl, -p3, 0.0)
        ang = rh + rl
        return math.cos(ang), math.sin(ang)

    @compile_fn
    def cdd_add(ar, arl, ai, ail, br, brl, bi, bil):
        rr, rrl = dd_add(ar, arl, br, brl)
        ri, ril = dd_add(ai, ail, bi, bil)
        return rr, rrl, ri, ril

    @compile_fn
    def cdd_mul(ar, arl, ai, ail, br, brl, bi, bil):
        p1h, p1l = dd_mul(ar, arl, br, brl)
        p2h, p2l = dd_mul(ai, ail, bi, bil)
        rr, rrl = dd_add(p1h, p1l, -p2h, -p2l)
        q1h, q1l = dd_mul(ar, arl, bi, bil)
        q2h, q2l = dd_mul(ai, ail, br, brl)
        ri, ril = dd_add(q1h, q1l, q2h, q2l)
        return rr, rrl, ri, ril

    @compile_fn
    def cdd_div(ar, arl, ai, ail, br, brl, bi, bil):
        scale = max(abs(br), abs(bi))
        _, e = math.frexp(scale)
        sar, sarl = math.ldexp(ar, -e), math.ldexp(arl, -e)
        sai, sail = math.ldexp(ai, -e), math.ldexp(ail, -e)
        sbr, sbrl = math.ldexp(br, -e), math.ldexp(brl, -e)
        sbi, sbil = math.ldexp(bi, -e), math.ldexp(bil, -e)
        d1h, d1l = dd_mul(sbr, sbrl, sbr, sbrl)
        d2h, d2l = dd_mul(sbi, sbil, sbi, sbil)
        dh, dl = dd_add(d1h, d1l, d2h, d2l)
        n1h, n1l = dd_mul(sar, sarl, sbr, sbrl)
        n2h, n2l = dd_mul(sai, sail, sbi, sbil)
        nr, nrl = dd_add(n1h, n1l, n2h, n2l)
        m1h, m1l = dd_mul(sai, sail, sbr, sbrl)
        m2h, m2l = dd_mul(sar, sarl, sbi, sbil)
        ni, nil = dd_add(m1h, m1l, -m2h, -m2l)
        rr, rrl = dd_div(nr, nrl, dh, dl)
        ri, ril = dd_div(ni, nil, dh, dl)
        return rr, rrl, ri, ril

    @compile_fn
    def cdd_sqrt(xr, xrl, xi, xil):
        if xr == 0.0 and xrl == 0.0 and xi == 0.0 and xil == 0.0:
            return 0.0, 0.0, 0.0, 0.0
        if xi == 0.0 and xil == 0.0:
            if xr >= 0.0:
                sr, srl = dd_sqrt(xr, xrl)
                return sr, srl, 0.0, 0.0
            si, sil = dd_sqrt(-xr, -xrl)
            return 0.0, 0.0, si, sil
        _, e = math.frexp(max(abs(xr), abs(xi)))
        ee = e - (e % 2)
        sxr, sxrl = math.ldexp(xr, -ee), math.ldexp(xrl, -ee)
        sxi, sxil = math.ldexp(xi, -ee), math.ldexp(xil, -ee)
        xr2h, xr2l = dd_mul(sxr, sxrl, sxr, sxrl)
        xi2h, xi2l = dd_mul(sxi, sxil, sxi, sxil)
        r2h, r2l = dd_add(xr2h, xr2l, xi2h, xi2l)
        mh, ml = dd_sqrt(r2h, r2l)
        if sxr >= 0.0:
            sh, sl = dd_add(mh, ml, sxr, sxrl)
            hh, hl = dd_mul(0.5, 0.0, sh, sl)
            ur, url = dd_sqrt(hh, hl)
            ui, uil = dd_div(sxi, sxil, 2.0 * ur, 2.0 * url)
        else:
            sh, sl = dd_add(mh, ml, -sxr, -sxrl)
            hh, hl = dd_mul(0.5, 0.0, sh, sl)
            u_abs, u_absl = dd_sqrt(hh, hl)
            if sxi < 0.0 or (sxi == 0.0 and sxil < 0.0):
                ui, uil = -u_abs, -u_absl
            else:
                ui, uil = u_abs, u_absl
            ur, url = dd_div(sxi, sxil, 2.0 * ui, 2.0 * uil)
        he = ee // 2
        return math.ldexp(ur, he), math.ldexp(url, he), math.ldexp(ui, he), math.ldexp(uil, he)

    @compile_fn
    def cdd_log(xr, xrl, xi, xil):
        _, e = math.frexp(max(abs(xr), abs(xi)))
        sxr, sxrl = math.ldexp(xr, -e), math.ldexp(xrl, -e)
        sxi, sxil = math.ldexp(xi, -e), math.ldexp(xil, -e)
        xr2h, xr2l = dd_mul(sxr, sxrl, sxr, sxrl)
        xi2h, xi2l = dd_mul(sxi, sxil, sxi, sxil)
        r2h, r2l = dd_add(xr2h, xr2l, xi2h, xi2l)
        lg_h, lg_l = dd_log(r2h, r2l)
        lrh, lrl = dd_mul(0.5, 0.0, lg_h, lg_l)
        eh, el = dd_mul(float(e), 0.0, _LN2_HI, _LN2_LO)
        reh, rel = dd_add(lrh, lrl, eh, el)
        imh, iml = dd_atan2(sxi, sxil, sxr, sxrl)
        return reh, rel, imh, iml

    @compile_fn
    def cdd_cbrt(xr, xrl, xi, xil):
        if xr == 0.0 and xrl == 0.0 and xi == 0.0 and xil == 0.0:
            return 0.0, 0.0, 0.0, 0.0
        _, e = math.frexp(max(abs(xr), abs(xi)))
        e3 = e // 3
        ee = 3 * e3
        sxr, sxrl = math.ldexp(xr, -ee), math.ldexp(xrl, -ee)
        sxi, sxil = math.ldexp(xi, -ee), math.ldexp(xil, -ee)
        ang = math.atan2(sxi, sxr) / 3.0
        mag = math.exp(math.log(math.hypot(sxr, sxi)) / 3.0)
        wr, wrl = mag * math.cos(ang), 0.0
        wi, wi_l = mag * math.sin(ang), 0.0
        for _ in range(3):
            w2r, w2rl, w2i, w2il = cdd_mul(wr, wrl, wi, wi_l, wr, wrl, wi, wi_l)
            qr, qrl, qi, qil = cdd_div(sxr, sxrl, sxi, sxil, w2r, w2rl, w2i, w2il)
            nr, nrl, ni, nil = cdd_add(2.0 * wr, 2.0 * wrl, 2.0 * wi, 2.0 * wi_l, qr, qrl, qi, qil)
            wr, wrl = dd_div(nr, nrl, 3.0, 0.0)
            wi, wi_l = dd_div(ni, nil, 3.0, 0.0)
        return math.ldexp(wr, e3), math.ldexp(wrl, e3), math.ldexp(wi, e3), math.ldexp(wi_l, e3)

    @compile_fn
    def i_series(v, mu, j, pref, count):
        term = 1.0 + 0.0j
        total = term
        corr = 0.0j
        for k in range(1, count):
            term *= v / (k * ((k + j) + mu))
            delta = term - corr
            new = total + delta
            corr = (new - total) - delta
            total = new
        return pref * total

    @compile_fn
    def k_seeds(w, v, mu, even, d):
        h = 1.0 + 0.0j
        total = 0.0j
        deriv = 0.0j
        tc = 0.0j
        dc = 0.0j
        for k in range(_TERMS):
            if k:
                t = mu / k
                even -= 0.5 * math.log1p(-(t * t))
                d -= atanhc(t) / k
                h *= v / (k * k)
            term = d * sinhc(mu * d)
            scale = h * math.exp(even)
            delta = scale * term - tc
            new = total + delta
            tc = (new - total) - delta
            total = new
            a, b = -mu * d.real, -mu * d.imag
            slope = math.exp(a) * complex(math.cos(b), math.sin(b))
            delta = scale * (2 * k * term + slope) - dc
            new = deriv + delta
            dc = (new - deriv) - delta
            deriv = new
        t = math.pi * mu
        sinc = (1.0 - t * t / 6.0) if abs(t) < 1e-4 else math.sin(t) / t
        k0 = -total / sinc
        r = max(abs(w.real), abs(w.imag))
        unit = complex(w.real / r, w.imag / r)
        if r < 2.0**-500:
            m_r, _ = math.frexp(r)
            d1 = (deriv / sinc) / (m_r * unit)
            return k0, d1
        d1 = (deriv / sinc) / unit
        return k0, complex(d1.real / r, d1.imag / r)

    @compile_fn
    def k_integral_scaled(w, inv, a):
        total = corr = 0.0j
        for k in range(-576, 45):
            s = 0.125 * k
            t = math.exp(s)
            p = 1.0 + (0.5 * t) * inv
            log_abs = math.log(math.hypot(p.real, p.imag))
            theta = (a - 1.0) * math.atan2(p.imag, p.real)
            mag = math.exp(a * s - t + (a - 1.0) * log_abs)
            delta = mag * complex(math.cos(theta), math.sin(theta)) - corr
            new = total + delta
            corr = (new - total) - delta
            total = new
        shift = 0 if a <= 1.5 else 1
        mu = a - (1 + shift)
        e, o = gamma_parts(mu)
        g = math.exp(e + mu * o)
        if shift:
            g /= a - 1.0
        phi = w.imag + 0.5 * math.atan2(w.imag, w.real)
        pref = math.sqrt(math.pi / (2.0 * abs(w)))
        return (0.125 * g * pref) * complex(math.cos(phi), -math.sin(phi)) * total

    @compile_fn
    def continue_value(kind, iv, kv, mu, j, left, lip, turn):
        p = full_phase(mu, j, lip) if left else 1.0 + 0.0j
        if kind == J or kind == Y:
            pr = phase(mu, j, turn)
            jv = pr * iv
            if kind == J:
                return p * jv if left else jv
            yv = (turn * 1j) * jv - (2.0 / math.pi) * pr.conjugate() * kv
            return p.conjugate() * yv + complex(0.0, 2 * lip * p.real) * jv if left else yv
        if kind == I:
            return p * iv if left else iv
        return p.conjugate() * kv - (math.pi * lip * 1j) * iv if left else kv

    @compile_fn
    def norm_scale(val, sh, sl):
        m = max(abs(val.real), abs(val.imag))
        if m == 0.0:
            return _ZERO, -1e9, 0.0
        _, ev = math.frexp(m)
        vn = complex(math.ldexp(val.real, -ev), math.ldexp(val.imag, -ev))
        nh, nl = dd_mul(float(ev), 0.0, _LN2_HI, _LN2_LO)
        sh2, sl2 = dd_add(sh, sl, nh, nl)
        return vn, sh2, sl2

    @compile_fn
    def continue_value_scaled(kind, iv, sih, sil, kv, skh, skl, mu, parity, left, lip, turn):
        ci = continue_value(kind, 1.0 + 0.0j, 0.0j, mu, parity, left, lip, turn)
        ck = continue_value(kind, 0.0j, 1.0 + 0.0j, mu, parity, left, lip, turn)
        ti = ci * iv
        tk = ck * kv
        has_i = (ti.real != 0.0 or ti.imag != 0.0) and (
            math.isfinite(ti.real) and math.isfinite(ti.imag)
        )
        has_k = (tk.real != 0.0 or tk.imag != 0.0) and (
            math.isfinite(tk.real) and math.isfinite(tk.imag)
        )
        if not has_i and not has_k:
            return _ZERO, 0.0, 0.0
        if not has_k:
            return norm_scale(ti, sih, sil)
        if not has_i:
            return norm_scale(tk, skh, skl)
        ti_n, sih_n, sil_n = norm_scale(ti, sih, sil)
        tk_n, skh_n, skl_n = norm_scale(tk, skh, skl)
        ds_h, ds_l = dd_add(sih_n, sil_n, -skh_n, -skl_n)
        if ds_h > 64.0:
            return ti_n, sih_n, sil_n
        if ds_h < -64.0:
            return tk_n, skh_n, skl_n
        if ds_h >= 0.0:
            fac = math.exp(-(ds_h + ds_l))
            return ti_n + tk_n * fac, sih_n, sil_n
        fac = math.exp(ds_h + ds_l)
        return tk_n + ti_n * fac, skh_n, skl_n

    @compile_fn
    def finalize_scaled(val, sh, sl, x_orig, y_orig):
        if not (math.isfinite(val.real) and math.isfinite(val.imag)):
            return _NAN, NUMERICAL_FAILURE
        val_n, sh_n, sl_n = norm_scale(val, sh, sl)
        if val_n.real == 0.0 and val_n.imag == 0.0:
            return _NAN, NUMERICAL_FAILURE
        if sh_n > 720.0:
            return _NAN, RANGE_ERROR
        if sh_n < -760.0:
            return _NAN, NUMERICAL_FAILURE
        k = int(round(sh_n / _LN2_HI))  # noqa: RUF046 (Numba returns float64)
        kh, kl = dd_mul(float(k), 0.0, _LN2_HI, _LN2_LO)
        rh, rl = dd_add(sh_n, sl_n, -kh, -kl)
        fac = math.exp(rh) * (1.0 + rl)
        re_out = math.ldexp(val_n.real * fac, k)
        im_out = math.ldexp(val_n.imag * fac, k)
        if not (math.isfinite(re_out) and math.isfinite(im_out)):
            return _NAN, RANGE_ERROR
        if re_out == 0.0 and im_out == 0.0:
            return _NAN, NUMERICAL_FAILURE
        if x_orig > 0.0 and y_orig == 0.0:
            im_out = 0.0
        return complex(re_out, im_out), OK

    @compile_fn
    def eval_u(m, p):
        start = _U_OFFSETS[m]
        stop = _U_OFFSETS[m + 1]
        p2 = p * p
        acc = 0.0 + 0.0j
        for idx in range(start, stop):
            acc = acc * p2 + _U_FLAT[idx]
        return acc * (p**m)

    @compile_fn
    def airy_maclaurin_dd(zr, zrl, zi, zil):
        z2r, z2rl, z2i, z2il = cdd_mul(zr, zrl, zi, zil, zr, zrl, zi, zil)
        fr, frl, fi, fil = 1.0, 0.0, 0.0, 0.0
        gr, grl, gi, gil = zr, zrl, zi, zil
        fp_r, fprl, fpi, fpil = 0.0, 0.0, 0.0, 0.0
        gpr, gprl, gpi, gpil = 1.0, 0.0, 0.0, 0.0
        tr, trl, ti, til = 1.0, 0.0, 0.0, 0.0
        sr, srl, si, sil = zr, zrl, zi, zil
        for k in range(1, 70):
            inv_dfh, inv_dfl = dd_div(1.0, 0.0, float(3 * k - 1), 0.0)
            inv_dgh, inv_dgl = dd_div(1.0, 0.0, float(3 * k), 0.0)
            p1r, p1rl, p1i, p1il = cdd_mul(tr, trl, ti, til, z2r, z2rl, z2i, z2il)
            p1r, p1rl, p1i, p1il = cdd_mul(p1r, p1rl, p1i, p1il, inv_dfh, inv_dfl, 0.0, 0.0)
            fp_r, fprl, fpi, fpil = cdd_add(fp_r, fprl, fpi, fpil, p1r, p1rl, p1i, p1il)
            p1r, p1rl, p1i, p1il = cdd_mul(p1r, p1rl, p1i, p1il, zr, zrl, zi, zil)
            tr, trl, ti, til = cdd_mul(p1r, p1rl, p1i, p1il, inv_dgh, inv_dgl, 0.0, 0.0)
            fr, frl, fi, fil = cdd_add(fr, frl, fi, fil, tr, trl, ti, til)

            p2r, p2rl, p2i, p2il = cdd_mul(sr, srl, si, sil, z2r, z2rl, z2i, z2il)
            p2r, p2rl, p2i, p2il = cdd_mul(p2r, p2rl, p2i, p2il, inv_dgh, inv_dgl, 0.0, 0.0)
            gpr, gprl, gpi, gpil = cdd_add(gpr, gprl, gpi, gpil, p2r, p2rl, p2i, p2il)
            inv_sh, inv_sl = dd_div(1.0, 0.0, float(3 * k + 1), 0.0)
            p2r, p2rl, p2i, p2il = cdd_mul(p2r, p2rl, p2i, p2il, zr, zrl, zi, zil)
            sr, srl, si, sil = cdd_mul(p2r, p2rl, p2i, p2il, inv_sh, inv_sl, 0.0, 0.0)
            gr, grl, gi, gil = cdd_add(gr, grl, gi, gil, sr, srl, si, sil)

            mag_t = abs(tr) + abs(ti) + abs(sr) + abs(si)
            mag_s = abs(fr) + abs(fi) + abs(gr) + abs(gi)
            if mag_t < 1e-34 * mag_s:
                break
        a1r, a1rl, a1i, a1il = cdd_mul(_AI_C1_HI, _AI_C1_LO, 0.0, 0.0, fr, frl, fi, fil)
        a2r, a2rl, a2i, a2il = cdd_mul(_AI_C2_HI, _AI_C2_LO, 0.0, 0.0, gr, grl, gi, gil)
        air, _, aii, _ = cdd_add(a1r, a1rl, a1i, a1il, -a2r, -a2rl, -a2i, -a2il)
        b1r, b1rl, b1i, b1il = cdd_mul(_AI_C1_HI, _AI_C1_LO, 0.0, 0.0, fp_r, fprl, fpi, fpil)
        b2r, b2rl, b2i, b2il = cdd_mul(_AI_C2_HI, _AI_C2_LO, 0.0, 0.0, gpr, gprl, gpi, gpil)
        aipr, _, aipi, _ = cdd_add(b1r, b1rl, b1i, b1il, -b2r, -b2rl, -b2i, -b2il)
        return complex(air, aii), complex(aipr, aipi), 0.0

    @compile_fn
    def airy_scaled(zr, zrl, zi, zil):
        z = complex(zr, zi)
        if abs(math.atan2(zi, zr)) <= math.pi / 3.0 and abs(z) > 5.5:
            rz = cmath.sqrt(z)
            w = (2.0 / 3.0) * z * rz
            inv = 1.0 / w
            s3 = math.sqrt(3.0)
            ai_h = (rz / (math.pi * s3)) * k_integral_scaled(w, inv, 5.0 / 6.0)
            aip_h = -(z / (math.pi * s3)) * k_integral_scaled(w, inv, 7.0 / 6.0)
            return ai_h, aip_h, -w.real
        return airy_maclaurin_dd(zr, zrl, zi, zil)

    @compile_fn
    def debye_sums(t_c, alpha_hi):
        sk = 1.0 + 0.0j
        si_sum = 1.0 + 0.0j
        inv_a = 1.0 / alpha_hi
        ak = inv_a
        sg = -1.0
        for k in range(1, 17):
            tm = eval_u(k, t_c) * ak
            sk += sg * tm
            si_sum += tm
            if abs(tm) < 1e-17:
                break
            ak *= inv_a
            sg = -sg
        return sk, si_sum

    @compile_fn
    def ab_poly(row, zeta_c):
        off = row * _AB_STRIDE
        acc = 0.0 + 0.0j
        for idx in range(off, off + _AB_STRIDE):
            acc = acc * zeta_c + _AB_TAYLOR[idx]
        return acc

    @compile_fn
    def stokes_add(i_hat, k_hat, s_hi, s_lo, mu, parity):
        e2 = math.exp(-2.0 * s_hi) * (1.0 - 2.0 * s_lo)
        return i_hat + (1j * full_phase(mu, parity, 1) / math.pi) * k_hat * e2

    @compile_fn
    def olver_ik(wq, alpha_hi, alpha_lo, mu, parity):
        r = max(wq.real, wq.imag)
        if r > 2.0 * alpha_hi:
            # Case 5A: large-argument Debye in u = alpha / wq, exact wq.imag carrier.
            ur, url, ui, uil = cdd_div(alpha_hi, alpha_lo, 0.0, 0.0, wq.real, 0.0, wq.imag, 0.0)
            u2r, u2rl, u2i, u2il = cdd_mul(ur, url, ui, uil, ur, url, ui, uil)
            o2r, o2rl, o2i, o2il = cdd_add(1.0, 0.0, 0.0, 0.0, u2r, u2rl, u2i, u2il)
            sur, surl, sui, suil = cdd_sqrt(o2r, o2rl, o2i, o2il)
            tr, _, ti, _ = cdd_div(ur, url, ui, uil, sur, surl, sui, suil)
            if abs(ur) + abs(ui) <= 0.1:
                g = 0.5
                sr, srl, si, sil = 0.5, 0.0, 0.0, 0.0
                pwr, pwrl, pwi, pwil = 1.0, 0.0, 0.0, 0.0
                for m in range(1, 18):
                    g *= -(2 * m - 1) / (2 * m + 2)
                    pwr, pwrl, pwi, pwil = cdd_mul(pwr, pwrl, pwi, pwil, u2r, u2rl, u2i, u2il)
                    c = g / (2 * m + 1)
                    sr, srl, si, sil = cdd_add(
                        sr, srl, si, sil, c * pwr, c * pwrl, c * pwi, c * pwil
                    )
                dr, drl, di, dil = cdd_mul(ur, url, ui, uil, sr, srl, si, sil)
                dr, drl, di, dil = cdd_mul(-alpha_hi, -alpha_lo, 0.0, 0.0, dr, drl, di, dil)
            else:
                denr, denrl, deni, denil = cdd_add(1.0, 0.0, 0.0, 0.0, sur, surl, sui, suil)
                f1r, f1rl, f1i, f1il = cdd_div(ur, url, ui, uil, denr, denrl, deni, denil)
                s_u_r, s_u_rl, s_u_i, s_u_il = cdd_add(ur, url, ui, uil, sur, surl, sui, suil)
                l_r, l_rl, l_i, l_il = cdd_log(s_u_r, s_u_rl, s_u_i, s_u_il)
                diff_r, diff_rl, diff_i, diff_il = cdd_add(
                    f1r, f1rl, f1i, f1il, -l_r, -l_rl, -l_i, -l_il
                )
                dr, drl, di, dil = cdd_mul(
                    alpha_hi, alpha_lo, 0.0, 0.0, diff_r, diff_rl, diff_i, diff_il
                )
            s_hi, s_lo = dd_add(wq.real, 0.0, dr, drl)
            carrier = complex(math.cos(wq.imag), math.sin(wq.imag))
            dc, ds = dd_sincos_reduced(di, dil)
            phase_tot = carrier * complex(dc, ds)
            ux, uy = wq.real / r, wq.imag / r
            m_u = math.hypot(ux, uy)
            ang_u = 0.5 * math.atan2(uy, ux)
            root_w = complex(math.cos(ang_u), -math.sin(ang_u)) / math.sqrt(m_u) / math.sqrt(r)
            pref = root_w / cmath.sqrt(complex(sur, sui))
            sk, si_sum = debye_sums(complex(tr, ti), alpha_hi)
            k_hat = math.sqrt(math.pi / 2.0) * pref * phase_tot.conjugate() * sk
            i_hat = (1.0 / math.sqrt(2.0 * math.pi)) * pref * phase_tot * si_sum
            ph_hi, ph_lo = dd_mul(_PI2_HI, _PI2_LO, alpha_hi, alpha_lo)
            im_tot_h, im_tot_l = dd_add(wq.imag, 0.0, di, dil)
            im_diff, _ = dd_add(im_tot_h, im_tot_l, -ph_hi, -ph_lo)
            if im_diff > 0.0 and -1e-9 <= s_hi < 40.0:
                i_hat = stokes_add(i_hat, k_hat, s_hi, s_lo, mu, parity)
            return i_hat, s_hi, s_lo, k_hat, -s_hi, -s_lo

        # Case 5B: r <= 2 * alpha
        if r < 2.0**-60 * alpha_hi:
            ux, uy = wq.real / r, wq.imag / r
            lr_h, lr_l = dd_log(r, 0.0)
            lu_h, lu_l = dd_log(math.hypot(ux, uy), 0.0)
            l2a_h, l2a_l = dd_log(2.0 * alpha_hi, 2.0 * alpha_lo)
            etar, etarl = dd_add(lr_h, lr_l, lu_h, lu_l)
            etar, etarl = dd_add(etar, etarl, -l2a_h, -l2a_l)
            etar, etarl = dd_add(etar, etarl, 1.0, 0.0)
            etai, etail = dd_atan2(uy, 0.0, ux, 0.0)
            s_hi, s_lo = dd_mul(alpha_hi, alpha_lo, etar, etarl)
            im_h, im_l = dd_mul(alpha_hi, alpha_lo, etai, etail)
            ph_c, ph_s = dd_sincos_reduced(im_h, im_l)
            car = complex(ph_c, ph_s)
            sk, si_sum = debye_sums(1.0 + 0.0j, alpha_hi)
            k_hat = math.sqrt(math.pi / (2.0 * alpha_hi)) * car.conjugate() * sk
            i_hat = (1.0 / math.sqrt(2.0 * math.pi * alpha_hi)) * car * si_sum
            return i_hat, s_hi, s_lo, k_hat, -s_hi, -s_lo

        # Moderate / turning-point argument 2^-60*alpha <= r <= 2*alpha
        nrh, nrl = dd_add(alpha_hi, alpha_lo, -wq.imag, 0.0)
        drh, drl, dih, dil = cdd_div(nrh, nrl, wq.real, 0.0, alpha_hi, alpha_lo, 0.0, 0.0)
        tmdr, tmdrl, tmdi, tmdil = cdd_add(2.0, 0.0, 0.0, 0.0, -drh, -drl, -dih, -dil)
        sigr, sigrl, sigi, sigil = cdd_mul(drh, drl, dih, dil, tmdr, tmdrl, tmdi, tmdil)
        sig_mag = math.hypot(sigr, sigi)
        sr, srl, si, sil = cdd_sqrt(sigr, sigrl, sigi, sigil)
        hh = hhl = hi = hil = 0.0
        if sig_mag <= 0.15:
            hh = 3.0 / 83.0
            for j in range(39, -1, -1):
                pr, prl, pi, pil = cdd_mul(hh, hhl, hi, hil, sigr, sigrl, sigi, sigil)
                ch, cl = dd_div(3.0, 0.0, float(2 * j + 3), 0.0)
                hh, hhl, hi, hil = cdd_add(ch, cl, 0.0, 0.0, pr, prl, pi, pil)
            s3r, s3rl, s3i, s3il = cdd_mul(sigr, sigrl, sigi, sigil, sr, srl, si, sil)
            s3r, s3rl = dd_div(s3r, s3rl, 3.0, 0.0)
            s3i, s3il = dd_div(s3i, s3il, 3.0, 0.0)
            wtpr, wtprl, wtpi, wtpil = cdd_mul(s3r, s3rl, s3i, s3il, hh, hhl, hi, hil)
        else:
            zor, zorl, zoi, zoil = cdd_div(
                wq.imag, 0.0, -wq.real, 0.0, alpha_hi, alpha_lo, 0.0, 0.0
            )
            numr, numrl, numi, numil = cdd_add(1.0, 0.0, 0.0, 0.0, sr, srl, si, sil)
            qr, qrl, qi, qil = cdd_div(numr, numrl, numi, numil, zor, zorl, zoi, zoil)
            lr, lrl, li, lil = cdd_log(qr, qrl, qi, qil)
            wtpr, wtprl, wtpi, wtpil = cdd_add(lr, lrl, li, lil, -sr, -srl, -si, -sil)

        Wtpr, Wtprl, Wtpi, Wtpil = cdd_mul(alpha_hi, alpha_lo, 0.0, 0.0, wtpr, wtprl, wtpi, wtpil)
        if math.hypot(Wtpr, Wtpi) < 24.0:
            # Subcase 5B-i: Olver Airy uniform expansion
            if sig_mag <= 0.15:
                h2r, h2rl, h2i, h2il = cdd_mul(hh, hhl, hi, hil, hh, hhl, hi, hil)
                h23r, h23rl, h23i, h23il = cdd_cbrt(h2r, h2rl, h2i, h2il)
                zh0r, zh0rl, zh0i, zh0il = cdd_mul(
                    sigr, sigrl, sigi, sigil, h23r, h23rl, h23i, h23il
                )
                zetar, zetarl, zetai, zetail = cdd_mul(
                    _C2M23_HI, _C2M23_LO, 0.0, 0.0, zh0r, zh0rl, zh0i, zh0il
                )
                h13r, h13rl, h13i, h13il = cdd_cbrt(hh, hhl, hi, hil)
                h16r, _, h16i, _ = cdd_sqrt(h13r, h13rl, h13i, h13il)
                pref_airy = _C2P13_HI * complex(h16r, h16i)
            else:
                w32r, w32rl, w32i, w32il = 1.5 * wtpr, 1.5 * wtprl, 1.5 * wtpi, 1.5 * wtpil
                rotr, rotrl, roti, rotil = cdd_mul(
                    w32r, w32rl, w32i, w32il, -_SQRT2_2_HI, -_SQRT2_2_LO, -_SQRT2_2_HI, -_SQRT2_2_LO
                )
                cbr, cbrl, cbi, cbil = cdd_cbrt(rotr, rotrl, roti, rotil)
                cb2r, cb2rl, cb2i, cb2il = cdd_mul(cbr, cbrl, cbi, cbil, cbr, cbrl, cbi, cbil)
                zetar, zetarl, zetai, zetail = -cb2i, -cb2il, cb2r, cb2rl
                qr, _, qi, _ = cdd_div(
                    4.0 * zetar, 4.0 * zetarl, 4.0 * zetai, 4.0 * zetail, sigr, sigrl, sigi, sigil
                )
                pref_airy = cmath.sqrt(cmath.sqrt(complex(qr, qi)))

            la_h, la_l = dd_log(alpha_hi, alpha_lo)
            la3_h, la3_l = dd_div(la_h, la_l, 3.0, 0.0)
            a13h, a13l = dd_exp(la3_h, la3_l)
            a23h, a23l = dd_mul(a13h, a13l, a13h, a13l)
            Z1r, Z1rl, Z1i, Z1il = cdd_mul(a23h, a23l, 0.0, 0.0, zetar, zetarl, zetai, zetail)

            zeta_c = complex(zetar, zetai)
            inv_a2 = 1.0 / (alpha_hi * alpha_hi)
            sumA = 1.0 + 0.0j
            sumB = 0.0 + 0.0j
            if abs(zeta_c) <= 0.65:
                apow = inv_a2
                for k in range(6):
                    sumA += ab_poly(k, zeta_c) * apow
                    apow *= inv_a2
                apow = 1.0
                for k in range(7):
                    sumB += ab_poly(6 + k, zeta_c) * apow
                    apow *= inv_a2
            else:
                p_inv = 1.0 / complex(sr, si)
                inv_w = 1.0 / complex(wtpr, wtpi)
                zh_c = 1.5 * complex(wtpr, wtpi) / zeta_c
                apow = 1.0
                for k in range(7):
                    if k > 0:
                        ak_val = 0.0 + 0.0j
                        iw = 1.0 + 0.0j
                        for s_i in range(2 * k + 1):
                            b_s = -((6 * s_i + 1) / (6 * s_i - 1)) * _AIRY_A[s_i]
                            ak_val += b_s * iw * eval_u(2 * k - s_i, p_inv)
                            iw *= inv_w
                        sumA += ak_val * apow
                    bk_val = 0.0 + 0.0j
                    iw = 1.0 + 0.0j
                    for s_i in range(2 * k + 2):
                        bk_val += _AIRY_A[s_i] * iw * eval_u(2 * k + 1 - s_i, p_inv)
                        iw *= inv_w
                    sumB += (-bk_val / zh_c) * apow
                    apow *= inv_a2

            tA = sumA / a13h
            tB = sumB / (alpha_hi * a23h)
            ai1 = aip1 = ai2 = aip2 = _ZERO
            s1 = s2 = 0.0
            zr, zrl, zi, zil = Z1r, Z1rl, Z1i, Z1il
            for branch in range(2):
                ai_b, aip_b, sb = airy_scaled(zr, zrl, zi, zil)
                if branch == 0:
                    ai1, aip1, s1 = ai_b, aip_b, sb
                    zr, zrl, zi, zil = cdd_mul(
                        Z1r, Z1rl, Z1i, Z1il, -0.5, 0.0, -_SQRT3_2_HI, -_SQRT3_2_LO
                    )
                else:
                    ai2, aip2, s2 = ai_b, aip_b, sb
            i_hat = phase(mu, parity, 1) * pref_airy * (ai1 * tA + aip1 * tB)
            rot_m = complex(-0.5, -_SQRT3_2_HI)
            k_pref = (math.pi * complex(_SQRT3_2_HI, -0.5)) * phase(mu, parity, -1) * pref_airy
            k_hat = k_pref * (ai2 * tA + rot_m * aip2 * tB)
            return i_hat, s1, 0.0, k_hat, s2, 0.0

        # Subcase 5B-ii: Olver Debye (|W_tp| >= 24)
        if wq.real == 0.0 and wq.imag > alpha_hi:
            z_im = wq.imag / alpha_hi
            s_z = complex(0.0, math.sqrt(z_im * z_im - 1.0))
        else:
            zc = complex(wq.real / alpha_hi, wq.imag / alpha_hi)
            s_z = cmath.sqrt(1.0 + zc * zc)
        pref_root = cmath.sqrt(1.0 / s_z)
        if wq.imag >= wq.real:
            s_hi, s_lo = -Wtpr, -Wtprl
            ph_c, ph_s = dd_sincos_reduced(Wtpi, Wtpil)
            car_i = phase(mu, parity, 1) * complex(ph_c, -ph_s)
            car_k = car_i.conjugate()
            stokes_on = (wtpi < 0.0) and not (wq.real == 0.0 and wq.imag <= alpha_hi)
        else:
            zr, zrl, zi, zil = cdd_div(wq.real, 0.0, wq.imag, 0.0, alpha_hi, alpha_lo, 0.0, 0.0)
            z2r, z2rl, z2i, z2il = cdd_mul(zr, zrl, zi, zil, zr, zrl, zi, zil)
            o2r, o2rl, o2i, o2il = cdd_add(1.0, 0.0, 0.0, 0.0, z2r, z2rl, z2i, z2il)
            szr, szrl, szi, szil = cdd_sqrt(o2r, o2rl, o2i, o2il)
            denr, denrl, deni, denil = cdd_add(1.0, 0.0, 0.0, 0.0, szr, szrl, szi, szil)
            qr, qrl, qi, qil = cdd_div(zr, zrl, zi, zil, denr, denrl, deni, denil)
            lr, lrl, li, lil = cdd_log(qr, qrl, qi, qil)
            etar, etarl, etai, etail = cdd_add(szr, szrl, szi, szil, lr, lrl, li, lil)
            s_hi, s_lo = dd_mul(alpha_hi, alpha_lo, etar, etarl)
            im_h, im_l = dd_mul(alpha_hi, alpha_lo, etai, etail)
            if wq.imag == 0.0:
                im_h, im_l = 0.0, 0.0
            ph_c, ph_s = dd_sincos_reduced(im_h, im_l)
            car_i = complex(ph_c, ph_s)
            car_k = complex(ph_c, -ph_s)
            stokes_on = False
        sk, si_sum = debye_sums(1.0 / s_z, alpha_hi)
        k_hat = math.sqrt(math.pi / (2.0 * alpha_hi)) * pref_root * car_k * sk
        i_hat = (1.0 / math.sqrt(2.0 * math.pi * alpha_hi)) * pref_root * car_i * si_sum
        if stokes_on and -1e-9 <= s_hi < 40.0:
            i_hat = stokes_add(i_hat, k_hat, s_hi, s_lo, mu, parity)
        return i_hat, s_hi, s_lo, k_hat, -s_hi, -s_lo

    @compile_fn
    def hankel_asymptotic(wq, mu, j, parity, terms):
        rw = max(wq.real, wq.imag)
        ux, uy = wq.real / rw, wq.imag / rw
        mu_u = math.hypot(ux, uy)
        den = mu_u * mu_u
        inv = complex((ux / den) / rw, (-uy / den) / rw)
        sk = 1.0 + 0.0j
        si = 1.0 + 0.0j
        tk = 1.0 + 0.0j
        ti = 1.0 + 0.0j
        for n in range(1, terms):
            lo = (j - n) + (mu + 0.5)
            if j == n - 1:
                lo = mu - 0.5
            hi = (j + n) + (mu - 0.5)
            fac = (inv * lo) * (hi / (2.0 * n))
            tk *= fac
            ti *= -fac
            sk += tk
            si += ti
            if n > j + 1 and abs(tk) < 1e-17 * abs(sk) and abs(ti) < 1e-17 * abs(si):
                break
        angle = 0.5 * math.atan2(uy, ux)
        root = complex(math.cos(angle), -math.sin(angle))
        carrier = complex(math.cos(wq.imag), math.sin(wq.imag))
        amp = math.sqrt(math.pi / (2.0 * mu_u)) / math.sqrt(rw)
        k_hat = amp * root * carrier.conjugate() * sk
        i_hat = (amp / math.pi) * root * carrier * si
        if wq.real < 40.0:
            i_hat = stokes_add(i_hat, k_hat, wq.real, 0.0, mu, parity)
        return i_hat, k_hat

    @compile_fn
    def eval_shift(
        kind,
        nu,
        n_hi,
        n_lo,
        w,
        rw,
        rho,
        wq,
        conj_w,
        left,
        lip,
        turn,
        shift,
        mu,
        want_i,
        want_k,
        x,
        y,
    ):
        parity = (int(n_lo % 4) + shift) % 4
        nh_f = float(n_hi) * 4294967296.0
        nl_f = float(n_lo)
        oh, ol = dd_add(nh_f, 0.0, nl_f, 0.0)
        alpha_hi, alpha_lo = dd_add(oh, ol, nu, 0.0)

        # Fast O(1) huge-argument shortcut when alpha^2 / rw < 2^-45.
        if rw >= 2.0**30 and (alpha_hi / rw) * alpha_hi < 2.0**-45:
            ih, kh = hankel_asymptotic(wq, mu, 0, parity, 0)
            if conj_w:
                ih, kh = ih.conjugate(), kh.conjugate()
            val_s, sh_s, sl_s = continue_value_scaled(
                kind, ih, wq.real, 0.0, kh, -wq.real, 0.0, mu, parity, left, lip, turn
            )
            return finalize_scaled(val_s, sh_s, sl_s, x, y)

        # Region 5: n >= 28 (alpha >= 28), all finite r > 0 and all angles.
        if n_hi > 0 or n_lo >= 28:
            ih, sih, sil, kh, skh, skl = olver_ik(wq, alpha_hi, alpha_lo, mu, parity)
            if conj_w:
                ih, kh = ih.conjugate(), kh.conjugate()
            val_s, sh_s, sl_s = continue_value_scaled(
                kind, ih, sih, sil, kh, skh, skl, mu, parity, left, lip, turn
            )
            return finalize_scaled(val_s, sh_s, sl_s, x, y)

        j = int(n_lo) + shift
        # Region 4: rho > 120, n <= 27
        if rho > 120.0:
            ih, kh = hankel_asymptotic(wq, mu, j, parity, 56)
            if conj_w:
                ih, kh = ih.conjugate(), kh.conjugate()
            val_s, sh_s, sl_s = continue_value_scaled(
                kind, ih, wq.real, 0.0, kh, -wq.real, 0.0, mu, parity, left, lip, turn
            )
            return finalize_scaled(val_s, sh_s, sl_s, x, y)

        # Region 3: 2.5 < rho <= 120, n <= 27
        if rw > 2.5 and rho > 2.5:
            inv = 1.0 / w
            if rho <= 35.0:
                k0 = k_integral_scaled(w, inv, abs(mu) + 0.5)
                k1 = k_integral_scaled(w, inv, mu + 1.5)
            else:
                _, k0 = hankel_asymptotic(wq, mu, 0, shift % 4, 56)
                _, k1 = hankel_asymptotic(wq, mu, 1, (shift + 1) % 4, 56)
                if conj_w:
                    k0, k1 = k0.conjugate(), k1.conjugate()
            skh, skl = -w.real, 0.0
            if j == 0:
                kj, kj1 = k0, k1
            else:
                ka, kb = k0, k1
                for kk in range(1, j + 1):
                    kbn = ka + (2.0 * (kk + mu) * inv) * kb
                    ka, kb = kb, kbn
                    kmag = max(abs(ka.real), abs(ka.imag), abs(kb.real), abs(kb.imag))
                    if kmag > 2.0**400 or (0.0 < kmag < 2.0**-400):
                        _, ke = math.frexp(kmag)
                        ka = complex(math.ldexp(ka.real, -ke), math.ldexp(ka.imag, -ke))
                        kb = complex(math.ldexp(kb.real, -ke), math.ldexp(kb.imag, -ke))
                        eh, el = dd_mul(float(ke), 0.0, _LN2_HI, _LN2_LO)
                        skh, skl = dd_add(skh, skl, eh, el)
                kj, kj1 = ka, kb
            ih = 0.0j
            sih, sil = -skh, -skl
            if want_i:
                m_ceil = int(math.ceil(rho))  # noqa: RUF046 (Numba returns float64)
                m_stop = max(j, m_ceil) + int(max(65.0, 0.9 * rho + 45.0))
                yn = 0.0j
                yc = 1.0 + 0.0j
                for kk in range(m_stop, j, -1):
                    yp = (2.0 * (kk + mu) * inv) * yc + yn
                    yn, yc = yc, yp
                    ymag = max(abs(yc.real), abs(yc.imag), abs(yn.real), abs(yn.imag))
                    if ymag > 2.0**400 or (0.0 < ymag < 2.0**-400):
                        _, ye = math.frexp(ymag)
                        yc = complex(math.ldexp(yc.real, -ye), math.ldexp(yc.imag, -ye))
                        yn = complex(math.ldexp(yn.real, -ye), math.ldexp(yn.imag, -ye))
                wronsk = w * (yc * kj1 + yn * kj)
                if wronsk.real == 0.0 and wronsk.imag == 0.0:
                    return _NAN, NUMERICAL_FAILURE
                ih = yc / wronsk
            val_s, sh_s, sl_s = continue_value_scaled(
                kind, ih, sih, sil, kj, skh, skl, mu, parity, left, lip, turn
            )
            return finalize_scaled(val_s, sh_s, sl_s, x, y)

        # Region 2: 0 < r <= 2.5, n <= 27 (covers the full small-argument disk uniformly).
        half = 0.5 * w
        v = half * half
        unit = complex(w.real / rw, w.imag / rw)
        lr_h, lr_l = dd_log(rw, 0.0)
        lu_h, lu_l = dd_log(0.5 * math.hypot(unit.real, unit.imag), 0.0)
        log_abs_h, log_abs_l = dd_add(lr_h, lr_l, lu_h, lu_l)
        ang_w = math.atan2(w.imag, w.real)
        log_half = complex(log_abs_h + log_abs_l, ang_w)
        even, odd = gamma_parts(mu)

        ih = 0.0j
        sih = sil = 0.0
        if want_i:
            p_ang = mu * ang_w
            pref_i = complex(math.cos(p_ang), math.sin(p_ang))
            mu_h, mu_l = dd_add(odd, 0.0, log_abs_h, log_abs_l)
            p_log_h, p_log_l = dd_mul(mu, 0.0, mu_h, mu_l)
            sih, sil = dd_add(even, 0.0, p_log_h, p_log_l)
            for kk in range(1, j + 1):
                pref_i *= (0.5 * unit) / (kk + mu)
                sih, sil = dd_add(sih, sil, lr_h, lr_l)
                pm = max(abs(pref_i.real), abs(pref_i.imag))
                if pm > 2.0**400 or (0.0 < pm < 2.0**-400):
                    _, pe = math.frexp(pm)
                    pref_i = complex(math.ldexp(pref_i.real, -pe), math.ldexp(pref_i.imag, -pe))
                    eh, el = dd_mul(float(pe), 0.0, _LN2_HI, _LN2_LO)
                    sih, sil = dd_add(sih, sil, eh, el)
            ih = i_series(v, mu, j, pref_i, _TERMS)

        kh = 0.0j
        skh = skl = 0.0
        if want_k:
            k0, k1 = k_seeds(w, v, mu, even, log_half + odd)
            if j == 0:
                kh = k0
            else:
                if rw < 2.0**-500:
                    m_r, e_r = math.frexp(rw)
                    skh, skl = dd_mul(float(-e_r), 0.0, _LN2_HI, _LN2_LO)
                else:
                    m_r, e_r = 1.0, 0
                if j == 1:
                    kh = k1
                else:
                    ka, kb = k0, k1
                    for kk in range(1, j):
                        if rw < 2.0**-500:
                            kbn = (
                                complex(math.ldexp(ka.real, 2 * e_r), math.ldexp(ka.imag, 2 * e_r))
                                + ((2.0 * (kk + mu) / m_r) / unit) * kb
                            )
                            eh, el = dd_mul(float(-e_r), 0.0, _LN2_HI, _LN2_LO)
                            skh, skl = dd_add(skh, skl, eh, el)
                        else:
                            kbn = ka + ((2.0 * (kk + mu) / rw) / unit) * kb
                        ka, kb = kb, kbn
                        kmag = max(abs(ka.real), abs(ka.imag), abs(kb.real), abs(kb.imag))
                        if kmag > 2.0**400 or (0.0 < kmag < 2.0**-400):
                            _, ke = math.frexp(kmag)
                            ka = complex(math.ldexp(ka.real, -ke), math.ldexp(ka.imag, -ke))
                            kb = complex(math.ldexp(kb.real, -ke), math.ldexp(kb.imag, -ke))
                            eh, el = dd_mul(float(ke), 0.0, _LN2_HI, _LN2_LO)
                            skh, skl = dd_add(skh, skl, eh, el)
                    kh = kb

        # Preserve exact half-ulp axis tie at integer order 1 and subnormal input.
        if (
            want_i
            and not want_k
            and nu == 0.0
            and j == 1
            and rw < 2.0**-1022
            and (x == 0.0 or y == 0.0)
        ):
            units = int(rw / _MIN_SUBNORMAL)
            away = (kind == I) == (y == 0.0)
            sub = (units // 2 + int(away and units % 2 != 0)) * _MIN_SUBNORMAL
            if sub == 0.0:
                return _NAN, NUMERICAL_FAILURE
            value = (
                complex(math.copysign(sub, x), 0.0)
                if y == 0.0
                else complex(0.0, math.copysign(sub, y))
            )
            return value, OK

        val_s, sh_s, sl_s = continue_value_scaled(
            kind, ih, sih, sil, kh, skh, skl, mu, parity, left, lip, turn
        )
        return finalize_scaled(val_s, sh_s, sl_s, x, y)

    @compile_fn
    def eval_one(kind, nu, z, n_hi, n_lo):
        nu = np.float64(nu)
        x, y = np.float64(z.real), np.float64(z.imag)
        r = max(abs(x), abs(y))
        if (
            (kind != J and kind != Y and kind != I and kind != K)
            or not (0.0 <= nu < 1.0)
            or not math.isfinite(x)
            or not math.isfinite(y)
            or n_hi < 0
            or n_lo < 0
        ):
            return _NAN, OUT_OF_DOMAIN
        if r == 0.0:
            if kind == K or kind == Y:
                return _NAN, SINGULAR
            return complex(1.0 if nu == 0.0 and n_hi == 0 and n_lo == 0 else 0.0, 0.0), OK
        left = x < 0.0
        lip = -1 if math.copysign(1.0, y) < 0.0 else 1
        qx, qy = (-x, -y) if left else (x, y)
        ordinary = kind == J or kind == Y
        turn = -1 if math.copysign(1.0, qy) < 0.0 else 1
        w = complex(turn * qy, -turn * qx) if ordinary else complex(qx, qy)
        shift = 1 if nu > 0.5 else 0
        mu = nu - shift
        want_i = kind != K or left
        want_k = kind == K or kind == Y
        rw = max(w.real, abs(w.imag))
        rho = math.hypot(w.real, w.imag) if rw < 2.0**500 else rw
        return eval_shift(
            kind,
            nu,
            n_hi,
            n_lo,
            w,
            rw,
            rho,
            complex(w.real, abs(w.imag)),
            w.imag < 0.0,
            left,
            lip,
            turn,
            shift,
            mu,
            want_i,
            want_k,
            x,
            y,
        )

    @compile_fn
    def fail(out, row, status):
        for col in range(out.shape[1]):
            out[row, col] = _NAN
        return status

    @compile_fn
    def fill(kind, nu, z, f_hi, f_lo, out, row):
        nu = np.float64(nu)
        x, y = np.float64(z.real), np.float64(z.imag)
        n_out = out.shape[1]
        r = max(abs(x), abs(y))
        if (
            (kind != J and kind != Y and kind != I and kind != K)
            or not (0.0 <= nu < 1.0)
            or not math.isfinite(x)
            or not math.isfinite(y)
            or f_hi < 0
            or f_lo < 0
        ):
            return fail(out, row, OUT_OF_DOMAIN)
        if n_out == 0:
            return OK
        if r == 0.0:
            if kind == K or kind == Y:
                return fail(out, row, SINGULAR)
            for col in range(n_out):
                out[row, col] = complex(
                    1.0 if nu == 0.0 and f_hi == 0 and f_lo == 0 and col == 0 else 0.0, 0.0
                )
            return OK

        left = x < 0.0
        lip = -1 if math.copysign(1.0, y) < 0.0 else 1
        qx, qy = (-x, -y) if left else (x, y)
        ordinary = kind == J or kind == Y
        turn = -1 if math.copysign(1.0, qy) < 0.0 else 1
        w = complex(turn * qy, -turn * qx) if ordinary else complex(qx, qy)
        shift = 1 if nu > 0.5 else 0
        mu = nu - shift
        want_i = kind != K or left
        want_k = kind == K or kind == Y
        rw = max(w.real, abs(w.imag))
        rho = math.hypot(w.real, w.imag) if rw < 2.0**500 else rw
        conj_w = w.imag < 0.0
        wq = complex(w.real, abs(w.imag))

        for col in range(n_out):
            lo_sum = f_lo + col
            n_lo = lo_sum % 4294967296
            n_hi = f_hi + lo_sum // 4294967296
            value, status = eval_shift(
                kind,
                nu,
                n_hi,
                n_lo,
                w,
                rw,
                rho,
                wq,
                conj_w,
                left,
                lip,
                turn,
                shift,
                mu,
                want_i,
                want_k,
                x,
                y,
            )
            if status != OK:
                return fail(out, row, status)
            out[row, col] = value
        return OK

    return eval_one, fill
