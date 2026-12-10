import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:get/get.dart';
import 'package:onnxruntime/onnxruntime.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';
import 'package:sqflite/sqflite.dart';

import 'log_service.dart';

/// A single retrieved knowledge-base chunk with its similarity score.
class RagChunk {
  final int id;
  final String source;
  final String content;
  final double score;

  const RagChunk({
    required this.id,
    required this.source,
    required this.content,
    required this.score,
  });
}

/// Lightweight offline RAG service using sqflite + pure-Dart cosine similarity
/// and local ONNX query embedding inference.
class RagService extends GetxService {
  static const String _dbAssetPath = 'assets/rag_knowledge.db';
  static const String _modelAssetPath = 'assets/embedder.onnx';
  static const String _vocabAssetPath = 'assets/vocab.txt';
  static const int _maxSeqLength = 128;

  Database? _db;
  OrtSession? _session;
  OrtSessionOptions? _sessionOptions;
  Map<String, int> _vocab = {};
  bool _ortEnvInitialized = false;

  final isReady = false.obs;
  final chunkCount = 0.obs;

  LogService? get _log {
    try {
      return Get.find<LogService>();
    } catch (_) {
      return null;
    }
  }

  /// Initialize SQLite knowledge base, WordPiece vocab, and ONNX embedder.
  /// Degrades gracefully if assets are not yet bundled.
  Future<RagService> init() async {
    try {
      await _initDatabase();
      await _initTokenizer();
      await _initOnnxSession();

      isReady.value = _db != null && _session != null && _vocab.isNotEmpty;
      if (isReady.value) {
        _log?.info(
          'RAG ready (${chunkCount.value} chunks indexed)',
          source: 'RAG',
        );
      } else {
        _log?.warn(
          'RAG initialized in inactive mode (missing DB or embedder assets)',
          source: 'RAG',
        );
      }
    } catch (e) {
      isReady.value = false;
      _log?.error('RAG initialization failed: $e', source: 'RAG');
    }
    return this;
  }

  Future<void> _initDatabase() async {
    final appDir = await getApplicationDocumentsDirectory();
    final dbPath = p.join(appDir.path, 'rag_knowledge.db');
    final dbFile = File(dbPath);

    if (!await dbFile.exists()) {
      try {
        final data = await rootBundle.load(_dbAssetPath);
        final bytes = data.buffer.asUint8List(
          data.offsetInBytes,
          data.lengthInBytes,
        );
        await dbFile.writeAsBytes(bytes, flush: true);
        _log?.info('Copied RAG database to $dbPath', source: 'RAG');
      } catch (e) {
        _log?.warn('Could not load $_dbAssetPath: $e', source: 'RAG');
        return;
      }
    }

    _db = await openDatabase(dbPath, readOnly: true);
    final countResult = await _db!.rawQuery(
      'SELECT COUNT(*) AS cnt FROM chunks',
    );
    chunkCount.value = Sqflite.firstIntValue(countResult) ?? 0;
  }

  Future<void> _initTokenizer() async {
    try {
      final vocabStr = await rootBundle.loadString(_vocabAssetPath);
      final lines = vocabStr.split('\n');
      final map = <String, int>{};
      for (int i = 0; i < lines.length; i++) {
        final token = lines[i].trimRight();
        if (token.isNotEmpty) {
          map[token] = i;
        }
      }
      _vocab = map;
    } catch (e) {
      _log?.warn('Could not load $_vocabAssetPath: $e', source: 'RAG');
    }
  }

  Future<void> _initOnnxSession() async {
    try {
      final modelData = await rootBundle.load(_modelAssetPath);
      final modelBytes = modelData.buffer.asUint8List(
        modelData.offsetInBytes,
        modelData.lengthInBytes,
      );
      OrtEnv.instance.init();
      _ortEnvInitialized = true;
      _sessionOptions = OrtSessionOptions();
      _session = OrtSession.fromBuffer(modelBytes, _sessionOptions!);
    } catch (e) {
      _log?.warn('Could not load $_modelAssetPath: $e', source: 'RAG');
    }
  }

  /// Compute L2-normalized embedding for [query] using local ONNX Runtime.
  Future<Float32List?> embedQuery(String query) async {
    if (_session == null || _vocab.isEmpty) return null;

    final tokenized = _tokenize(query);
    final seqLen = tokenized.inputIds.length;
    final shape = [1, seqLen];

    OrtValueTensor? inputIdsTensor;
    OrtValueTensor? attentionMaskTensor;
    OrtValueTensor? tokenTypeIdsTensor;
    OrtRunOptions? runOptions;
    List<OrtValue?>? outputs;

    try {
      inputIdsTensor = OrtValueTensor.createTensorWithDataList(
        Int64List.fromList(tokenized.inputIds),
        shape,
      );
      attentionMaskTensor = OrtValueTensor.createTensorWithDataList(
        Int64List.fromList(tokenized.attentionMask),
        shape,
      );

      final inputs = <String, OrtValue>{
        'input_ids': inputIdsTensor,
        'attention_mask': attentionMaskTensor,
      };

      if (_session!.inputNames.contains('token_type_ids')) {
        tokenTypeIdsTensor = OrtValueTensor.createTensorWithDataList(
          Int64List.fromList(tokenized.tokenTypeIds),
          shape,
        );
        inputs['token_type_ids'] = tokenTypeIdsTensor;
      }

      runOptions = OrtRunOptions();
      outputs = _session!.run(runOptions, inputs);
      if (outputs.isEmpty || outputs.first == null) return null;

      final rawOutput = outputs.first!.value;
      final pooled = _poolAndNormalize(rawOutput, tokenized.attentionMask);
      return pooled;
    } catch (e) {
      _log?.error('Query embedding failed: $e', source: 'RAG');
      return null;
    } finally {
      inputIdsTensor?.release();
      attentionMaskTensor?.release();
      tokenTypeIdsTensor?.release();
      runOptions?.release();
      if (outputs != null) {
        for (final out in outputs) {
          out?.release();
        }
      }
    }
  }

  /// Search the local SQLite knowledge base for the top-[topK] matching chunks.
  Future<List<RagChunk>> search(
    String query, {
    int topK = 3,
    double minScore = 0.25,
  }) async {
    if (!isReady.value || _db == null || query.trim().isEmpty) {
      return const [];
    }

    final queryVec = await embedQuery(query);
    if (queryVec == null || queryVec.isEmpty) return const [];

    final rows = await _db!.query(
      'chunks',
      columns: ['id', 'source', 'content', 'embedding'],
    );
    if (rows.isEmpty) return const [];

    final request = _SimilaritySearchRequest(
      queryVector: queryVec,
      rows: rows,
      topK: topK,
      minScore: minScore,
    );

    if (rows.length > 200) {
      return compute(_rankChunksIsolate, request);
    }
    return _rankChunksIsolate(request);
  }

  /// Retrieve top-K chunks and format them into a prompt context block.
  Future<String> buildContextPrompt(
    String query, {
    int topK = 3,
    double minScore = 0.25,
  }) async {
    final chunks = await search(query, topK: topK, minScore: minScore);
    if (chunks.isEmpty) return '';

    final buffer = StringBuffer()
      ..writeln(
        'Use the following retrieved knowledge base context to answer the '
        'user\'s question accurately. If the context is not relevant, rely on '
        'your general knowledge.',
      )
      ..writeln();

    for (int i = 0; i < chunks.length; i++) {
      final chunk = chunks[i];
      final sourceLabel = chunk.source.isNotEmpty ? chunk.source : 'local';
      buffer.writeln('[Context ${i + 1} | Source: $sourceLabel]');
      buffer.writeln(chunk.content.trim());
      buffer.writeln();
    }

    return buffer.toString().trim();
  }

  // ── WordPiece Tokenizer ───────────────────────────────────────────────────

  _TokenizedInput _tokenize(String text) {
    final clsId = _vocab['[CLS]'] ?? 101;
    final sepId = _vocab['[SEP]'] ?? 102;
    final unkId = _vocab['[UNK]'] ?? 100;
    final padId = _vocab['[PAD]'] ?? 0;

    final basicTokens = _basicTokenize(text);
    final wordPieceIds = <int>[clsId];

    for (final token in basicTokens) {
      if (wordPieceIds.length >= _maxSeqLength - 1) break;
      final subIds = _wordPieceTokenize(token, unkId);
      for (final id in subIds) {
        if (wordPieceIds.length >= _maxSeqLength - 1) break;
        wordPieceIds.add(id);
      }
    }
    wordPieceIds.add(sepId);

    final actualLen = wordPieceIds.length;
    final attentionMask = List<int>.filled(_maxSeqLength, 0);
    final tokenTypeIds = List<int>.filled(_maxSeqLength, 0);
    final inputIds = List<int>.filled(_maxSeqLength, padId);

    for (int i = 0; i < actualLen; i++) {
      inputIds[i] = wordPieceIds[i];
      attentionMask[i] = 1;
    }

    return _TokenizedInput(
      inputIds: inputIds,
      attentionMask: attentionMask,
      tokenTypeIds: tokenTypeIds,
    );
  }

  List<String> _basicTokenize(String text) {
    final normalized = text.toLowerCase().trim();
    if (normalized.isEmpty) return const [];

    final tokens = <String>[];
    final current = StringBuffer();

    for (final rune in normalized.runes) {
      final ch = String.fromCharCode(rune);
      if (ch.trim().isEmpty) {
        if (current.isNotEmpty) {
          tokens.add(current.toString());
          current.clear();
        }
      } else if (_isPunctuation(rune)) {
        if (current.isNotEmpty) {
          tokens.add(current.toString());
          current.clear();
        }
        tokens.add(ch);
      } else {
        current.write(ch);
      }
    }
    if (current.isNotEmpty) {
      tokens.add(current.toString());
    }
    return tokens;
  }

  bool _isPunctuation(int rune) {
    if ((rune >= 33 && rune <= 47) ||
        (rune >= 58 && rune <= 64) ||
        (rune >= 91 && rune <= 96) ||
        (rune >= 123 && rune <= 126)) {
      return true;
    }
    return false;
  }

  List<int> _wordPieceTokenize(String word, int unkId) {
    if (_vocab.containsKey(word)) {
      return [_vocab[word]!];
    }

    final subIds = <int>[];
    int start = 0;
    while (start < word.length) {
      int end = word.length;
      int? matchedId;
      while (start < end) {
        final substr = start == 0
            ? word.substring(start, end)
            : '##${word.substring(start, end)}';
        final id = _vocab[substr];
        if (id != null) {
          matchedId = id;
          break;
        }
        end--;
      }
      if (matchedId == null) {
        return [unkId];
      }
      subIds.add(matchedId);
      start = end;
    }
    return subIds;
  }

  // ── Pooling & Normalization ───────────────────────────────────────────────

  Float32List? _poolAndNormalize(dynamic rawOutput, List<int> attentionMask) {
    if (rawOutput is! List || rawOutput.isEmpty) return null;

    final firstBatch = rawOutput.first;
    if (firstBatch is! List || firstBatch.isEmpty) return null;

    late Float32List vec;

    // 2D output: [1, hidden_dim]
    if (firstBatch.first is num) {
      vec = Float32List(firstBatch.length);
      for (int i = 0; i < firstBatch.length; i++) {
        vec[i] = (firstBatch[i] as num).toDouble();
      }
    }
    // 3D output: [1, seq_len, hidden_dim] -> mean pooling with attention mask
    else if (firstBatch.first is List) {
      final seqLen = firstBatch.length;
      final hiddenDim = (firstBatch.first as List).length;
      vec = Float32List(hiddenDim);
      double maskSum = 0.0;

      for (int t = 0; t < seqLen; t++) {
        final mask = t < attentionMask.length ? attentionMask[t] : 0;
        if (mask == 0) continue;
        maskSum += 1.0;
        final tokenVec = firstBatch[t] as List;
        for (int d = 0; d < hiddenDim; d++) {
          vec[d] += (tokenVec[d] as num).toDouble();
        }
      }

      if (maskSum > 0) {
        for (int d = 0; d < hiddenDim; d++) {
          vec[d] /= maskSum;
        }
      }
    } else {
      return null;
    }

    return _l2Normalize(vec);
  }

  static Float32List _l2Normalize(Float32List vec) {
    double sumSq = 0.0;
    for (int i = 0; i < vec.length; i++) {
      sumSq += vec[i] * vec[i];
    }
    final norm = math.sqrt(sumSq);
    if (norm > 1e-12) {
      for (int i = 0; i < vec.length; i++) {
        vec[i] = vec[i] / norm;
      }
    }
    return vec;
  }

  @override
  void onClose() {
    _db?.close();
    _db = null;
    _session?.release();
    _session = null;
    _sessionOptions?.release();
    _sessionOptions = null;
    if (_ortEnvInitialized) {
      OrtEnv.instance.release();
      _ortEnvInitialized = false;
    }
    super.onClose();
  }
}

class _TokenizedInput {
  final List<int> inputIds;
  final List<int> attentionMask;
  final List<int> tokenTypeIds;

  const _TokenizedInput({
    required this.inputIds,
    required this.attentionMask,
    required this.tokenTypeIds,
  });
}

class _SimilaritySearchRequest {
  final Float32List queryVector;
  final List<Map<String, Object?>> rows;
  final int topK;
  final double minScore;

  const _SimilaritySearchRequest({
    required this.queryVector,
    required this.rows,
    required this.topK,
    required this.minScore,
  });
}

/// Pure-Dart cosine similarity ranking (safe to run inside compute() isolate).
List<RagChunk> _rankChunksIsolate(_SimilaritySearchRequest req) {
  final queryVec = req.queryVector;
  final qLen = queryVec.length;
  final scored = <RagChunk>[];

  for (final row in req.rows) {
    final blob = row['embedding'];
    if (blob is! Uint8List || blob.lengthInBytes < 4) continue;

    final aligned = blob.offsetInBytes % 4 == 0
        ? blob
        : Uint8List.fromList(blob);
    final chunkVec = aligned.buffer.asFloat32List(
      aligned.offsetInBytes,
      aligned.lengthInBytes ~/ 4,
    );

    if (chunkVec.length != qLen) continue;

    double dot = 0.0;
    double normA = 0.0;
    double normB = 0.0;
    for (int i = 0; i < qLen; i++) {
      final a = queryVec[i];
      final b = chunkVec[i];
      dot += a * b;
      normA += a * a;
      normB += b * b;
    }

    final denom = math.sqrt(normA) * math.sqrt(normB);
    if (denom <= 1e-12) continue;

    final score = dot / denom;
    if (score >= req.minScore) {
      scored.add(
        RagChunk(
          id: (row['id'] as num?)?.toInt() ?? 0,
          source: (row['source'] as String?) ?? '',
          content: (row['content'] as String?) ?? '',
          score: score,
        ),
      );
    }
  }

  scored.sort((a, b) => b.score.compareTo(a.score));
  if (scored.length > req.topK) {
    return scored.sublist(0, req.topK);
  }
  return scored;
}
