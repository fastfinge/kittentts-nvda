import os
import sys
import threading
import queue
from pathlib import Path
import re
import difflib

# Add the libs directory to sys.path so we can import dependencies
libs_path = os.path.join(os.path.dirname(__file__), "libs")
if libs_path not in sys.path:
	sys.path.insert(0, libs_path)

# Patch xml module if it's already loaded but missing submodules
# This happens in NVDA where xml is a built-in or standard library module
# but might be stripped down. We want to use our local full xml package.
import sys
if 'xml' in sys.modules:
	xml_module = sys.modules['xml']
	local_xml_path = os.path.join(libs_path, 'xml')
	if hasattr(xml_module, '__path__') and local_xml_path not in xml_module.__path__:
		# Append our local path to the xml module's search path
		# We prepend it to prefer our version
		xml_module.__path__.insert(0, local_xml_path)
		# Force reload of submodules if they failed before? 
		# For now, just ensuring path is correct should allow subsequent imports to succeed.

import numpy as np
import synthDriverHandler
from logHandler import log
import nvwave
from synthDriverHandler import synthIndexReached, synthDoneSpeaking
from autoSettingsUtils.driverSetting import NumericDriverSetting, BooleanDriverSetting
from speech.commands import IndexCommand

# KittenTTS imports
from misaki import en, espeak
import phonemizer
import onnxruntime as ort

def basic_english_tokenize(text):
	"""Basic English tokenizer that splits on whitespace and punctuation."""
	tokens = re.findall(r"\w+|[^\w\s]", text)
	return tokens

class TextCleaner:
	def __init__(self, dummy=None):
		_pad = "$"
		_punctuation = ';:,.!?¡¿—…"«»"" '
		_letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
		_letters_ipa = "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"

		symbols = [_pad] + list(_punctuation) + list(_letters) + list(_letters_ipa)
		
		dicts = {}
		for i in range(len(symbols)):
			dicts[symbols[i]] = i

		self.word_index_dictionary = dicts

	def __call__(self, text):
		indexes = []
		for char in text:
			try:
				indexes.append(self.word_index_dictionary[char])
			except KeyError:
				pass
		return indexes

def split_into_sentences(text, max_len=120):
	"""
	Splits text into chunks based on sentence endings, keeping chunks below max_len if possible.
	"""
	chunks = []
	current_chunk = ""
	# Split by punctuation that ends a sentence, keeping the delimiter
	# We use a lookbehind/lookahead or just capturing group to keep delimiter
	parts = re.split(r'([.;!?,]+)', text)
	
	# parts will be ["Hello", ".", " World", "?", ""]
	
	i = 0
	while i < len(parts):
		part = parts[i]
		delimiter = ""
		if i + 1 < len(parts):
			delimiter = parts[i+1]
			i += 1
		
		candidate = part + delimiter
		if len(current_chunk) + len(candidate) > max_len:
			if current_chunk:
				chunks.append(current_chunk)
			current_chunk = candidate
		else:
			current_chunk += candidate
		i += 1
	
	if current_chunk:
		chunks.append(current_chunk)
	
	return chunks

class KittenTTS_1_Onnx:
	def __init__(self, model_path, voices_path):
		"""Initialize KittenTTS with model and voice data."""
		self.model_path = model_path
		self.voices = np.load(voices_path)
		
		# Set session options to avoid conflicts or heavy resource usage if needed
		sess_options = ort.SessionOptions()
		# sess_options.intra_op_num_threads = 1
		self.session = ort.InferenceSession(model_path, sess_options)
		
		# Initialize phonemizer
		self.phonemizer = phonemizer.backend.EspeakBackend(
			language="en-us", preserve_punctuation=True, with_stress=True
		)
		self.text_cleaner = TextCleaner()
		
		# Available voices
		self.available_voices = [
			'expr-voice-2-m', 'expr-voice-2-f', 'expr-voice-3-m', 'expr-voice-3-f', 
			'expr-voice-4-m', 'expr-voice-4-f', 'expr-voice-5-m', 'expr-voice-5-f'
		]
	
	def _prepare_inputs(self, text: str, voice: str, speed: float = 1.0) -> dict:
		"""Prepare ONNX model inputs from text and voice parameters."""
		if voice not in self.available_voices:
			# Fallback to default if voice not found
			voice = self.available_voices[0]
		
		# Phonemize the input text
		phonemes_list = self.phonemizer.phonemize([text])
		if not phonemes_list or not phonemes_list[0].strip():
			return None
		
		# Process phonemes to get token IDs
		phonemes = basic_english_tokenize(phonemes_list[0])
		phonemes = ' '.join(phonemes)
		tokens = self.text_cleaner(phonemes)
		
		if not tokens:
			return None

		# Add start and end tokens
		tokens.insert(0, 0)
		tokens.append(0)
		
		input_ids = np.array([tokens], dtype=np.int64)
		ref_s = self.voices[voice]

		# Ensure style is 2D (Batch, Dim)
		if len(ref_s.shape) == 1:
			ref_s = ref_s[np.newaxis, :]
		
		return {
			"input_ids": input_ids,
			"style": ref_s,
			"speed": np.array([speed], dtype=np.float32),
		}
	
	def generate(self, text: str, voice: str = "expr-voice-5-m", speed: float = 1.0) -> np.ndarray:
		"""Synthesize speech from text.
		
		Returns:
			Audio data as numpy array (float32)
		"""
		if not text.strip():
			return np.array([], dtype=np.float32)

		onnx_inputs = self._prepare_inputs(text, voice, speed)
		
		if onnx_inputs is None:
			return np.array([], dtype=np.float32)
		
		outputs = self.session.run(None, onnx_inputs)
		
		# Trim audio
		audio = outputs[0][5000:-10000]

		return audio

class SynthDriver(synthDriverHandler.SynthDriver):
	"""
	NVDA Synth Driver for KittenTTS.
	"""
	name = "kitten-tts"
	description = "KittenTTS"

	@classmethod
	def check(cls):
		return True

	def __init__(self):
		super().__init__()
		self._minimodel = False
		self._load_model()

		self._sample_rate = 24000
		self._player = nvwave.WavePlayer(
			channels=1,
			samplesPerSec=self._sample_rate,
			bitsPerSample=16
		)
		
		# Initialize settings with defaults
		self._voice = "expr-voice-5-m"
		self._rate = 50 # NVDA rate
		
		self._job_queue = queue.Queue()
		self._generation = 0
		self._generation_lock = threading.Lock()
		self._stop_event = threading.Event()
		self._worker_thread = threading.Thread(target=self._worker, daemon=True)
		self._worker_thread.start()

	def _load_model(self):
		model_dir = Path(__file__).parent / "models"
		if self._minimodel:
			model_path = str(model_dir / "mini" / "kitten_tts_mini_v0_1.onnx")
		else:
			model_path = str(model_dir / "nano" / "kitten_tts_nano_v0_2.onnx")
		
		# Check for voices.npz in the specific model folder first, then root
		voices_path = Path(model_path).parent / "voices.npz"
		if not voices_path.exists():
			voices_path = model_dir / "voices.npz"
		
		try:
			self._tts = KittenTTS_1_Onnx(model_path=model_path, voices_path=str(voices_path))
		except Exception:
			log.error(f"Failed to initialize KittenTTS with model {model_path}", exc_info=True)
			raise RuntimeError("KittenTTS initialization failed")

	def _worker(self):
		while not self._stop_event.is_set():
			try:
				job = self._job_queue.get(timeout=0.5)
			except queue.Empty:
				continue
			
			generation, text, index_map, voice_name, rate = job
			
			with self._generation_lock:
				if generation != self._generation:
					self._job_queue.task_done()
					continue
			
			try:
				self._process_job(generation, text, index_map, voice_name, rate)
			except Exception:
				log.error("Error in KittenTTS worker", exc_info=True)
				synthDoneSpeaking.notify(synth=self)
			finally:
				self._job_queue.task_done()

	def _process_job(self, job_generation, text, index_map, voice_name, rate):
		try:
			# Calculate speed from rate
			# rate 0..100 maps to speed 0.5..2.0
			speed = 0.5 + (rate / 100.0) * 1.5
			
			# Check cancellation before synthesis
			with self._generation_lock:
				if self._generation != job_generation:
					return
			
			# Split text into chunks to avoid ONNX shape errors with long text
			chunks = split_into_sentences(text)
			current_offset = 0

			for chunk_text in chunks:
				if not chunk_text.strip():
					current_offset += len(chunk_text)
					continue
				
				# Check cancellation
				with self._generation_lock:
					if self._generation != job_generation:
						return

				audio = self._tts.generate(chunk_text, voice=voice_name, speed=speed)
				
				# Filter indices for this chunk
				# Indices are global offsets.
				# An index belongs to this chunk if it's within [current_offset, current_offset + len(chunk_text))
				chunk_indices = []
				for char_pos, idx in index_map:
					if current_offset <= char_pos < current_offset + len(chunk_text):
						chunk_indices.append(idx)
				
				if len(audio) > 0:
					audio_data = np.clip(audio * 32767, -32768, 32767).astype(np.int16).tobytes()
					
					with self._generation_lock:
						if self._generation != job_generation:
							return
					
					# Fire indices
					for idx in chunk_indices:
						synthIndexReached.notify(synth=self, index=idx)
					
					self._player.feed(audio_data)
				
				current_offset += len(chunk_text)
			
			self._player.idle()
			synthDoneSpeaking.notify(synth=self)

		except Exception as e:
			raise e

	def speak(self, speechSequence):
		text = ""
		index_map = [] 

		for item in speechSequence:
			if isinstance(item, str):
				text += item
			elif isinstance(item, IndexCommand):
				index_map.append((len(text), item.index))

		if not text.strip():
			synthDoneSpeaking.notify(synth=self)
			return

		with self._generation_lock:
			generation = self._generation

		# Push to queue
		self._job_queue.put((generation, text, index_map, self._voice, self._rate))

	def cancel(self):
		with self._generation_lock:
			self._generation += 1
		
		# Clear queue
		while not self._job_queue.empty():
			try:
				self._job_queue.get_nowait()
				self._job_queue.task_done()
			except queue.Empty:
				break
		
		self._player.stop()

	def pause(self, switch):
		self._player.pause(switch)

	def terminate(self):
		self._stop_event.set()
		self._player.stop()
		self._player.close()
		self._worker_thread.join()

	def _get_availableVoices(self):
		voices = {}
		for name in self._tts.available_voices:
			voices[name] = synthDriverHandler.VoiceInfo(name, name)
		return voices

	def _get_voice(self):
		return self._voice

	def _set_voice(self, value):
		self._voice = value

	def _get_rate(self):
		return self._rate

	def _set_rate(self, value):
		self._rate = value

	def _get_minimodel(self):
		return self._minimodel

	def _set_minimodel(self, value):
		self._minimodel = value
		self._load_model()

	supportedSettings = (
		synthDriverHandler.SynthDriver.VoiceSetting(),
		synthDriverHandler.SynthDriver.RateSetting(),
		BooleanDriverSetting("minimodel", "Use Larger Model (slower)", False),
	)

	supportedNotifications = {synthIndexReached, synthDoneSpeaking}