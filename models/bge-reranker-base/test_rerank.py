"""Synthetic Chinese networking + MCU rerank test against local /v1/rerank."""
import json
import os
import sys
import time
import urllib.error
import urllib.request

URL = os.getenv('RERANK_URL', 'http://127.0.0.1:18083/v1/rerank')
HEALTH = os.getenv('RERANK_HEALTH', 'http://127.0.0.1:18083/health')
API_KEY = os.getenv('RERANK_API_KEY', '').strip()
if not API_KEY and os.getenv('RERANK_API_KEY_FILE'):
    try:
        API_KEY = open(os.environ['RERANK_API_KEY_FILE'], encoding='ascii').read().strip()
    except OSError:
        API_KEY = ''

CASES = [
    {
        'query': 'TCP 建立连接时为什么需要使用随机的初始序列号（ISN）',
        'relevant': 'TCP 三次握手中客户端和服务端各发送 syn 并携带随机初始序列号 ISN，目的是防止网络中滞留的历史重复连接请求被误认为新连接，同时降低伪造和序列号预测风险。',
        'docs': [
            'TCP 三次握手中客户端和服务端各自选择随机初始序列号 ISN，可以避免旧连接留下的重复报文段扰乱新连接，并提高序列号安全性。',
            'UDP 是无连接的传输层协议，不建立握手，因此没有初始序列号交换过程，只保留端口和校验和。',
            'ARP 协议通过广播请求把 IPv4 地址解析为局域网内的以太网 MAC 地址。',
            'DNS 默认使用 53 端口，可以通过 UDP 或 TCP 完成域名查询和响应。',
            '交换机的 MAC 地址表根据收到帧的源 MAC 自动学习和老化。',
            'TLS 握手在 TCP 连接建立后进行，用于协商加密套件和验证服务器证书。',
        ],
        'expect_index': 0,
    },
    {
        'query': '802.11 无线局域网中 CSMA/CA 如何缓解隐藏节点造成的碰撞',
        'relevant': '802.11 的 CSMA/CA 使用随机退避计时和确认帧 ACK；隐藏节点问题可通过可选的 RTS/CTS 握手预约信道，让其他节点在 NAV 期间静默，从而减少碰撞。',
        'docs': [
            '802.11 采用 CSMA/CA 先听后发并配合随机退避，隐藏节点场景可以使用 RTS/CTS 请求与允许发送帧预约信道，其他站点根据 NAV 推迟访问。',
            'CSMA/CD 主要用于早期共享式以太网，通过检测冲突并发送 jam 信号后再退避重试。',
            'Wi-Fi 6 引入 OFDMA 和 MU-MIMO，主要是提升多用户并发效率。',
            '蓝牙低功耗使用跳频和广播信道，不属于 802.11 标准家族。',
            '交换机转发帧时依据 MAC 地址表，不会因为无线隐藏节点而执行 RTS 握手。',
            'RIP 是基于距离向量的内部网关路由协议，以跳数为度量。',
        ],
        'expect_index': 0,
    },
    {
        'query': 'STM32F103 用 USART DMA 发送数据，为什么关闭串口或切换 RS485 前要等 TC 标志而不是 TXE',
        'relevant': 'STM32 USART 的 TXE 只表示发送数据寄存器已空、数据已转移进移位寄存器；TC（Transmission Complete）表示移位寄存器也发送完毕且总线空闲，因此停用外设或切 RS485 方向前必须等 TC。',
        'docs': [
            'USART 的 TXE 标志仅说明发送数据寄存器为空，最后一位仍在移位寄存器中；TC 标志表示整个数据帧包括停止位都已发送完成，适合关闭 USART 或切换 RS485 收发方向。',
            'STM32 的 RXNE 标志表示接收数据寄存器非空，读取 DR 后可清除。',
            'DMA 的 TC 是传输完成中断，与 USART 外设内部的 TC 同名但含义不同。',
            'I2C 的 STOP 位用于主机产生停止条件并释放总线。',
            'STM32F103 的 GPIO 模式由 CRL/CRH 寄存器配置。',
            'SPI 是带片选信号的全双工同步串行接口。',
        ],
        'expect_index': 0,
    },
    {
        'query': 'I2C 总线的 SDA 和 SCL 为什么采用开漏输出并需要外接上拉电阻',
        'relevant': 'I2C 要求 SDA/SCL 使用开漏或开集电极输出，配合上拉电阻实现线与逻辑，任何设备拉低都能通知总线，也支持多主机仲裁和不同电压域电平适配。',
        'docs': [
            'I2C 的 SDA 和 SCL 为开漏输出，必须通过上拉电阻建立高电平，这样多个设备只能主动拉低，实现线与、避免推挽短路并支持仲裁。',
            'UART 的 TX 和 RX 通常使用推挽输出，空闲高电平，不需要共享总线仲裁。',
            'SPI 主机通过片选 CS 选择从机，时钟由主机单向输出。',
            'CAN 总线使用差分信号 CAN_H 和 CAN_L，依靠终端电阻吸收反射。',
            'USB 使用差分 D+/D- 半双工通信，由主机轮询调度。',
            '开漏输出在电平转换场景也常与上拉电阻配合使用。',
        ],
        'expect_index': 0,
    },
    {
        'query': 'ESP32 被看门狗复位后，程序里如何判断是不是任务看门狗超时以及如何避免反复重启',
        'relevant': 'ESP-IDF 可在启动时读取 esp_reset_reason() 判断 WDT 或 panic；任务看门狗超时应让长循环定期喂狗或拆分阻塞，必要时提高超时时间并记录 panic 信息。',
        'docs': [
            'ESP32 使用 ESP-IDF 时可调用 esp_reset_reason() 区分任务看门狗、中断看门狗、panic 或掉电复位，并通过定期 vTaskDelay 或合理喂狗避免任务看门狗超时。',
            'ESP32 的深度睡眠可以通过 RTC 定时器唤醒，复位原因显示为深睡唤醒。',
            'FreeRTOS 的队列用于任务间传递数据，信号量用于同步和资源计数。',
            'STM32 独立看门狗 IWDG 时钟来自内部 LSI，一旦启动无法停止。',
            'Wi-Fi 信道规划主要影响同频干扰和吞吐率，与 ESP32 复位原因无关。',
            'ESP32 的 VFS 层把文件系统挂载为路径，例如 /spiffs。',
        ],
        'expect_index': 0,
    },
    {
        'query': '单片机采集 ADC 电压时数值抖动明显，硬件和软件分别有什么常见滤波方法',
        'relevant': '硬件可用 RC 低通滤波、磁珠和去耦电容稳定参考电压；软件可用多次采样求平均、滑动窗口均值、中值滤波和一阶低通滤波来抑制抖动。',
        'docs': [
            'ADC 采样抖动可由电源噪声和参考电压波动引起，硬件常用 RC 低通滤波与去耦电容，软件可用中值平均、滑动窗口均值或一阶低通滤波。',
            'DMA 通道可以自动把 ADC 结果搬运到内存，减少 CPU 中断次数。',
            'PWM 通过改变占空比调节平均输出电压，常用于电机调速和 LED 调光。',
            '看门狗定时器超时会复位单片机，用来提升系统可靠性。',
            '数码管动态扫描需要按位轮流点亮并保持足够刷新率。',
            'RS232 电平与 TTL 电平不同，需要电平转换芯片。',
        ],
        'expect_index': 0,
    },
]


def post(payload, api_key=API_KEY):
    headers = {'Content-Type': 'application/json'}
    if api_key:
        headers['Authorization'] = f'Bearer {api_key}'
    data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(URL, data=data, headers=headers, method='POST')
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode('utf-8'))
            return resp.status, body, time.perf_counter() - started
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode('utf-8', 'replace'), time.perf_counter() - started


def get_health():
    headers = {'Authorization': f'Bearer {API_KEY}'} if API_KEY else {}
    req = urllib.request.Request(HEALTH, headers=headers)
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode('utf-8'))


def main():
    report = {'health_before': get_health(), 'cases': [], 'latencies': {}}
    # First call includes model load
    status, body, elapsed = post({
        'model': 'bge-reranker-base',
        'query': CASES[0]['query'],
        'documents': CASES[0]['docs'],
        'top_n': len(CASES[0]['docs']),
    })
    assert status == 200, (status, body)
    report['cold_load_and_first_rerank_ms'] = round(elapsed * 1000, 1)

    for case in CASES:
        status, body, elapsed = post({
            'model': 'bge-reranker-base',
            'query': case['query'],
            'documents': case['docs'],
            'top_n': len(case['docs']),
        })
        assert status == 200, (status, body)
        results = body['results']
        assert len(results) == len(case['docs'])
        assert sorted(r['index'] for r in results) == list(range(len(case['docs'])))
        best = results[0]
        expect = case['expect_index']
        score_by_index = {r['index']: r['relevance_score'] for r in results}
        assert best['index'] == expect, (case['query'], best, score_by_index)
        assert all(score_by_index[expect] > score_by_index[i] for i in range(len(results)) if i != expect)
        report['cases'].append({
            'query': case['query'],
            'top1_index': best['index'],
            'top1_score': round(best['relevance_score'], 4),
            'second_score': round(results[1]['relevance_score'], 4),
            'elapsed_ms': round(elapsed * 1000, 1),
            'tokens': body['usage']['total_tokens'],
        })

    # warm latency with 1, 8, 32 documents
    base_docs = CASES[0]['docs']
    for count in (1, 8, 32):
        docs = (base_docs * ((count + len(base_docs) - 1) // len(base_docs)))[:count]
        samples = []
        for _ in range(3):
            status, body, elapsed = post({
                'model': 'bge-reranker-base',
                'query': CASES[0]['query'],
                'documents': docs,
                'top_n': min(5, count),
            })
            assert status == 200, (status, body)
            assert len(body['results']) == min(5, count)
            samples.append(elapsed * 1000)
        report['latencies'][f'{count}_docs_ms'] = [round(x, 1) for x in samples]

    # dict documents + return_documents
    status, body, _ = post({
        'query': CASES[1]['query'],
        'documents': [{'text': d} for d in CASES[1]['docs']],
        'top_n': 2,
        'return_documents': True,
    })
    assert status == 200 and body['results'][0]['index'] == 0
    assert body['results'][0]['document']['text'] == CASES[1]['docs'][0]
    report['dict_documents_ok'] = True

    # validation checks
    status, _, _ = post({'query': '测试', 'documents': []})
    assert status == 400, status
    status, _, _ = post({'documents': ['x']})
    assert status == 400, status
    status, _, _ = post({'query': '测试', 'documents': ['x'], 'top_n': 0})
    assert status == 400, status
    report['validation_ok'] = True

    if API_KEY:
        status, _, _ = post({'query': '测试', 'documents': ['x']}, api_key='wrong-key')
        assert status == 401, status
        status, _, _ = post({'query': '测试', 'documents': ['x']}, api_key='')
        assert status == 401, status
        report['auth_ok'] = True

    report['health_after'] = get_health()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print('ALL_RERANK_TESTS_PASSED')


if __name__ == '__main__':
    main()
