/*
 * Photodiode amplifier sampler
 * XIAO ESP32-S3 + ADS1256 / Zephyr
 *
 *   p		pause / resume CSV streaming
 *   o		debug print (raw readings, for calibrating the photodiodes)
 *   x		LED off (dark readings: photodiode + amplifier offsets)
 *   m		LED_TRAIN: the training data's light (colour A0/20/20, see LED_TRAIN_COLOUR)
 *   f		LED_FULL: the same colour as bright as it goes (FF/33/33, x1.6)
 *   a		alternate LED_TRAIN / LED_FULL every sample (brightness calibration)
 *   g, G	same as m, f
 *   w, W	white 0x40 / white 0xFF (white 0xFF is the boot setting: most light, least noise; models
 *		trained on takes recorded at it, takes_training.ipynb, use it as is)
 *
 * The last two CSV columns are the LED setting and led_ms, the time since the LED was last set
 * by a command or at power-up (the LED warms up for minutes after being dark). The setting is
 * the level of white (0-255), or a colour code (LED_CODE_*, > 255); it changes only between
 * samples, so each sample was measured at one setting. Readers that only know the columns
 * before them ignore them.
 *
 * ADS1256 channels:
 * AIN0 = Vref, AIN1..AIN7 = Vo1..Vo7 (seven photodiode amplifier outputs, through a 10k/15k divider)
 * Each Vo is read differentially against Vref (AINk - AIN0, one conversion), Vref against AINCOM at
 * the start and the end of every sample (averaged), all at PGA 16 (+/-312 mV; the inputs are
 * 50-210 mV, the differences -40..+120 mV). The vo*_uv columns are still the voltage at the ADC
 * pin (difference + Vref), as with the single-ended reads at PGA 1 before 2026-12-01.
 *
 * Output is CSV-formatted; all other output lines start with '#'.
 */

#include <errno.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

#include <zephyr/device.h>
#include <zephyr/devicetree.h>
#include <zephyr/drivers/led_strip.h>
#include <zephyr/drivers/uart.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>
#include <zephyr/sys/util.h>

#include "ads1256.h"

/* ------------------------------------------------------------------ */
/* Constants                                                          */
/* ------------------------------------------------------------------ */

#define DIV_NUM 25 // Output voltage divider (10k + 15k)
#define DIV_DEN 15 // Output voltage divider top (15k)
#define R1_OHMS 150000LL // Feedback resistor

#define SAMPLE_PERIOD_MS 250 // 5/s
#define ADS_DRATE ADS1256_DRATE_60SPS // 30 or 50 might help
#define ADS_PGA ADS1256_PGA_16 // was 1 (2026-12-01): the ADC's noise dominated the dim channels
#define ADS_BUFFER true

#define INPUT_POLL_MS 5

static bool streaming = true;

/* ------------------------------------------------------------------ */
/* Command queue (serial input -> main)           */
/* ------------------------------------------------------------------ */

enum cmd {
	CMD_DEBUG,
	CMD_TOGGLE_STREAM,
	CMD_LED,		/* arg: level 0-255 */
	CMD_LED_ALTERNATE
};

struct cmd_msg {
	uint8_t cmd;
	int16_t arg;
};

K_MSGQ_DEFINE(cmd_q, sizeof(struct cmd_msg), 8, 2);

static void post_cmd(enum cmd c, int16_t arg)
{
	struct cmd_msg m = {.cmd = (uint8_t)c, .arg = arg};

	(void)k_msgq_put(&cmd_q, &m, K_NO_WAIT);
}

/* ------------------------------------------------------------------ */
/* LED (one NeoPixel, white)                                          */
/* ------------------------------------------------------------------ */

#define LED_WHITE_LOW  0x40 // white levels: 'w' / 'W' (full white draws ~60 mA)
#define LED_WHITE_FULL 0xFF
#define LED_RESET_US 300   // pixel latches a frame after >= 80 us low (SK6812); also reset-delay in the overlay

/*
 * The colour the ML training data was really recorded in. Before 2026-12-01 the firmware set
 * the LED once, at boot, and the first frame after power-up arrives shifted by one bit (see
 * led_boot): "white 0x40" (G R B W = 40 40 40 00) was shown as G R B W = A0 20 20 00, and
 * "white 0xFF" as FF FF FF 80 (white die on at half). LED_TRAIN_COLOUR reproduces the former
 * on purpose; LED_TRAIN_COLOUR_FULL is the same colour scaled up as far as it goes (x 1.59).
 * Reported in the led column as LED_CODE_* (> 255, so they can't be mistaken for white levels).
 * led_colour_test.py, 2026-12-01: the light pattern of A0/20/20 matched the 11-30 demo takes to
 * 2.3 % rms (white 0x40: 15 %), and FF/33/33 is x1.596 on every photodiode (same colour).
 */
#define LED_CODE_TRAIN_COLOUR      1064
#define LED_CODE_TRAIN_COLOUR_FULL 1255
#define LED_TRAIN LED_CODE_TRAIN_COLOUR      // the light of the ML training data (confirmed by led_colour_test.py)
#define LED_FULL  LED_CODE_TRAIN_COLOUR_FULL // the most light in that colour
#define LED_BOOT  LED_WHITE_FULL             // setting at power-up (the light new training data is recorded at)
static const struct led_rgb led_train_colour = {.r = 0x20, .g = 0xA0, .b = 0x20};
static const struct led_rgb led_train_colour_full = {.r = 0x33, .g = 0xFF, .b = 0x33};

static const struct device *const neopixel = DEVICE_DT_GET(DT_ALIAS(led_strip));
static uint16_t led_level;     // LED setting of the samples being measured now (white level or LED_CODE_*)
static bool led_alternate;     // switch LED_TRAIN <-> LED_FULL after every sample
static int64_t led_since_ms;   // uptime when the LED was last set by a command / at power-up

// Show `px` on the NeoPixel and report it as `code`. It holds its colour while powered.
static int led_show(struct led_rgb px, uint16_t code)
{
	int err;

	if (!device_is_ready(neopixel)) {
		return -ENODEV;
	}
	err = led_strip_update_rgb(neopixel, &px, 1);
	if (err == 0) {
		led_level = code;
	}
	return err;
}

// White at `level` (0-255), or a colour code (LED_CODE_*).
static int led_set(uint16_t level)
{
	switch (level) {
	case LED_CODE_TRAIN_COLOUR:
		return led_show(led_train_colour, level);
	case LED_CODE_TRAIN_COLOUR_FULL:
		return led_show(led_train_colour_full, level);
	default: {
		uint8_t w = MIN(level, 0xFF);

		return led_show((struct led_rgb){.r = w, .g = w, .b = w}, w);
	}
	}
}

/*
 * The SPI driver holds the data line high from power-up until its first transfer, and the pixel
 * reads that as an extra leading '1': the first frame is shifted by one bit. A throwaway frame
 * takes that bit; after the reset time the real one arrives intact, like every later frame.
 */
static int led_boot(uint16_t level)
{
	struct led_rgb off = {0};

	if (!device_is_ready(neopixel)) {
		return -ENODEV;
	}
	(void)led_strip_update_rgb(neopixel, &off, 1);
	k_busy_wait(LED_RESET_US);
	return led_set(level);
}

/* ------------------------------------------------------------------ */
/* Serial input (USB console -> commands)                             */
/* ------------------------------------------------------------------ */

static const struct device *const console_dev =
	DEVICE_DT_GET(DT_CHOSEN(zephyr_console));

static void input_thread(void *a, void *b, void *c)
{
	size_t n = 0;

	ARG_UNUSED(a);
	ARG_UNUSED(b);
	ARG_UNUSED(c);

	while (1) {
		unsigned char ch;

		if (uart_poll_in(console_dev, &ch) != 0) {
			k_sleep(K_MSEC(INPUT_POLL_MS));
			continue;
		}

		if (ch == '\n' && n == 0) {
			continue; // CRLF
		}

		if (ch == 'p') {
			n = 0;
			post_cmd(CMD_TOGGLE_STREAM, 0);
		} else if (ch == 'o') {
			n = 0;
			post_cmd(CMD_DEBUG, 0);
		} else if (ch == 'x' || ch == 'm' || ch == 'f' || ch == 'g' || ch == 'G' || ch == 'w' || ch == 'W') {
			n = 0;
			post_cmd(CMD_LED, ch == 'x' ? 0 : (ch == 'm' || ch == 'g') ? LED_TRAIN
					  : (ch == 'f' || ch == 'G') ? LED_FULL
					  : ch == 'w' ? LED_WHITE_LOW : LED_WHITE_FULL);
		} else if (ch == 'a') {
			n = 0;
			post_cmd(CMD_LED_ALTERNATE, 0);
		} else {
			n = 0; // unknown key
		}
	}
}

K_THREAD_DEFINE(input_tid, 1024, input_thread, NULL, NULL, NULL, 7, 0, 0);

/* ------------------------------------------------------------------ */
/* ADC                                                                */
/* ------------------------------------------------------------------ */

#define VREF_IDX  0
#define NUM_SIG   7	/* photodiode channels */
#define NUM_CH    (1 + NUM_SIG)	/* Vref + signals; channel i is AINi */

static const struct ads1256 adc =
	ADS1256_DT_GET(DT_NODELABEL(ads1256), ADS_PGA, ADS_BUFFER);

struct measurement {
	int32_t raw[NUM_CH];   /* Vref vs AINCOM (mean of two reads), Vo_k - Vref */
	int32_t uv[NUM_CH];    /* voltage at each ADC pin [uV] */
	int64_t nv[NUM_CH];    /* the same in nV (currents are computed from these) */
	int64_t i_pa[NUM_SIG]; /* photodiode currents in picoamps */
	bool clipped;          /* a conversion hit full scale */
};

static int adc_read(uint8_t mux, int32_t *raw, bool *clipped)
{
	int err = ads1256_read_mux(&adc, mux, raw);

	if (err < 0) {
		printk("# ERROR adc read MUX %02x (%d)\n", mux, err);
		return err;
	}
	if (*raw >= ADS1256_RAW_MAX || *raw <= -ADS1256_RAW_MAX) {
		*clipped = true;
	}
	return 0;
}

static int measure(struct measurement *m)
{
	const uint8_t vref_mux = (VREF_IDX << 4) | ADS1256_AINCOM;
	int32_t vref_raw[2];
	int err;

	m->clipped = false;
	err = adc_read(vref_mux, &vref_raw[0], &m->clipped);
	for (size_t s = 0; s < NUM_SIG && err == 0; s++) { /* Vo_k - Vref in one conversion */
		err = adc_read((uint8_t)(((1 + s) << 4) | VREF_IDX), &m->raw[1 + s], &m->clipped);
	}
	if (err == 0) {
		err = adc_read(vref_mux, &vref_raw[1], &m->clipped);
	}
	if (err < 0) {
		return err;
	}

	m->raw[VREF_IDX] = (vref_raw[0] + vref_raw[1]) / 2;
	m->nv[VREF_IDX] = (ads1256_raw_to_nv(&adc, vref_raw[0]) + ads1256_raw_to_nv(&adc, vref_raw[1])) / 2;
	for (size_t s = 0; s < NUM_SIG; s++) {
		m->nv[1 + s] = ads1256_raw_to_nv(&adc, m->raw[1 + s]) + m->nv[VREF_IDX];
	}
	for (size_t i = 0; i < NUM_CH; i++) {
		m->uv[i] = (int32_t)(m->nv[i] / 1000);
	}

	for (size_t s = 0; s < NUM_SIG; s++) {
		/* nV / ohm = nA = 1e3 pA */
		int64_t vo_amp_nv = m->nv[1 + s] * DIV_NUM / DIV_DEN;

		m->i_pa[s] = ((vo_amp_nv - m->nv[VREF_IDX]) * 1000LL) / R1_OHMS;
	}

	return 0;
}

/* ADC health. Since 2026-12-01 the ADC sometimes returns fixed garbage (exactly 0, or about -0.86 / -1.18 V)
 * on some channels, the next sample has one channel too high, and Vref reads ~10 % off. A changed register
 * (e.g. the ADC reset itself after a supply / wiring glitch) would explain it, and is never noticed after
 * ads1256_init. So: check the registers before every sample and re-initialise if they changed, and never
 * send a sample with impossible values (or the one right after it). Warnings go out as '#' lines. */
static int adc_check(void)
{
	uint8_t r[4];
	int err = ads1256_check(&adc, ADS_DRATE, r);

	if (err == 0) {
		return 0;
	}
	if (err > 0) {
		printk("# WARNING ADS1256 settings changed (STATUS..DRATE %02x %02x %02x %02x): re-initialising\n",
		       r[0], r[1], r[2], r[3]);
	} else {
		printk("# WARNING ADS1256 register read failed (%d): re-initialising\n", err);
	}
	err = ads1256_init(&adc, ADS_DRATE);
	if (err < 0) {
		printk("# ERROR ADS1256 re-init (%d)\n", err);
	}
	return -EAGAIN;
}

/* All channels are positive in normal operation (amplifier outputs ~50-210 mV even with the LED off). */
static bool plausible(const struct measurement *m)
{
	if (m->clipped) { /* out of the PGA's range: more light than expected, or a failed read */
		return false;
	}
	for (size_t i = 0; i < NUM_CH; i++) {
		/* a failed read gives exactly 0 or a large negative value (seen at PGA 1, 2026-12-01) */
		if (m->uv[i] <= 0 || m->raw[i] == 0) {
			return false;
		}
	}
	return true;
}

/* ------------------------------------------------------------------ */
/* Prints and handlers                                                */
/* ------------------------------------------------------------------ */

static void print_csv_header(void)
{
	printk("#t_ms,vref_uv");
	for (int i = 1; i <= NUM_SIG; i++) {
		printk(",vo%d_uv", i);
	}
	for (int i = 1; i <= NUM_SIG; i++) {
		printk(",i%d_pa", i);
	}
	printk(",led,led_ms\n");
}

static void print_csv(int64_t t_ms, const struct measurement *m, uint16_t led, int64_t led_ms)
{
	printk("%" PRId64 ",%" PRId32, t_ms, m->uv[VREF_IDX]);
	for (size_t i = 1; i < NUM_CH; i++) {
		printk(",%" PRId32, m->uv[i]);
	}
	for (size_t s = 0; s < NUM_SIG; s++) {
		printk(",%" PRId64, m->i_pa[s]);
	}
	printk(",%u,%" PRId64 "\n", led, led_ms);
}

static void print_debug(const struct measurement *m)
{
	printk("# DEBUG Vref: raw=%d  %d uV%s\n", (int)m->raw[VREF_IDX],
	       (int)m->uv[VREF_IDX], m->clipped ? "  (a conversion CLIPPED)" : "");
	for (size_t s = 0; s < NUM_SIG; s++) {
		printk("# DEBUG Vo%d: raw=%d (Vo-Vref)  pin %d uV |"
		       " I=%" PRId64 " pA\n",
		       (int)(s + 1), (int)m->raw[1 + s],
		       (int)m->uv[1 + s], m->i_pa[s]);
	}
	printk("\n");
}

static void handle_debug(void)
{
	struct measurement m;
	uint8_t r[4];
	int err = ads1256_check(&adc, ADS_DRATE, r);

	printk("# DEBUG ADS1256 STATUS..DRATE: %02x %02x %02x %02x (%s)\n", r[0], r[1], r[2], r[3],
	       err == 0 ? "as configured" : err > 0 ? "CHANGED" : "read failed");
	if (measure(&m) == 0) {
		print_debug(&m);
	}
}

static void handle_cmd(const struct cmd_msg *msg)
{
	switch (msg->cmd) {
	case CMD_DEBUG:
		handle_debug();
		break;
	case CMD_TOGGLE_STREAM:
		streaming = !streaming;
		if (streaming) {
			print_csv_header();
		} else {
			printk("# Streaming stopped\n");
		}
		break;
	case CMD_LED:
		led_alternate = false;
		if (led_set((uint16_t)msg->arg) < 0) {
			printk("# ERROR NeoPixel\n");
		}
		led_since_ms = k_uptime_get();
		break;
	case CMD_LED_ALTERNATE:
		led_alternate = true;
		led_since_ms = k_uptime_get();
		break;
	}
}

int main(void)
{
	int err;

	if (!device_is_ready(console_dev)) {
		return 0;
	}

	err = led_boot(LED_BOOT);
	led_since_ms = k_uptime_get();
	if (err < 0) {
		printk("# ERROR NeoPixel (%d)\n", err);
	}

	err = ads1256_init(&adc, ADS_DRATE);
	if (err < 0) {
		printk("# ERROR ADS1256 init (%d)\n", err);
		return 0;
	}

	print_csv_header();

	int64_t next_ms = k_uptime_get();

	while (1) {
		struct cmd_msg msg;

		// If no command arrives before next_ms, we take a sample.
		if (k_msgq_get(&cmd_q, &msg, K_TIMEOUT_ABS_MS(next_ms)) == 0) {
			handle_cmd(&msg);
			continue;
		}

		if (streaming && adc_check() == 0) {
			static bool after_bad; // the sample after a bad one has had a channel too high
			struct measurement m;
			int64_t now = k_uptime_get();

			if (measure(&m) == 0) {
				if (!plausible(&m)) {
					printk(m.clipped ? "# WARNING ADC input out of range (PGA): sample dropped\n"
							 : "# WARNING ADC returned impossible values: sample dropped\n");
					after_bad = true;
				} else if (after_bad) {
					after_bad = false;
				} else {
					print_csv(now, &m, led_level, now - led_since_ms);
				}
			}
		}
		if (led_alternate) { // between samples, so the next one is all at the other level
			(void)led_set(led_level == LED_TRAIN ? LED_FULL : LED_TRAIN);
		}

		next_ms += SAMPLE_PERIOD_MS;
		if (next_ms < k_uptime_get()) {
			next_ms = k_uptime_get() + SAMPLE_PERIOD_MS;
		}
	}

	return 0;
}
