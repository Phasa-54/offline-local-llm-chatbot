import 'package:get/get.dart';
import 'package:hive/hive.dart';

import '../models/chat_model.dart';

/// Persistence layer for chats using Hive.
class ChatStorageService extends GetxService {
  late Box<ChatModel> _chatsBox;
  late Box _settingsBox;

  Future<ChatStorageService> init() async {
    _chatsBox = Hive.box<ChatModel>('chats');
    _settingsBox = Hive.box('settings');
    return this;
  }

  // ── Chats ────────────────────────────────────────────────────

  List<ChatModel> getAllChats() {
    final chats = _chatsBox.values.toList();
    chats.sort((a, b) => b.updatedAt.compareTo(a.updatedAt));
    return chats;
  }

  ChatModel? getChat(String id) {
    try {
      return _chatsBox.values.firstWhere((c) => c.id == id);
    } catch (_) {
      return null;
    }
  }

  Future<void> saveChat(ChatModel chat) async {
    chat.updatedAt = DateTime.now();
    await _chatsBox.put(chat.id, chat);
  }

  Future<void> deleteChat(String id) async {
    await _chatsBox.delete(id);
  }

  Future<void> deleteAllChats() async {
    await _chatsBox.clear();
  }

  // ── Settings ─────────────────────────────────────────────────

  static const _defaultSystemPrompt =
      'You are a helpful, accurate, and concise offline AI assistant. '
      'Answer questions clearly using the provided knowledge base context when available.';

  String get globalSystemPrompt {
    final stored = _settingsBox.get('global_system_prompt') as String?;
    if (stored == null) return _defaultSystemPrompt;
    return stored;
  }

  set globalSystemPrompt(String value) =>
      _settingsBox.put('global_system_prompt', value);

  double get defaultTemperature =>
      (_settingsBox.get('temperature', defaultValue: 0.7) as num).toDouble();

  set defaultTemperature(double value) =>
      _settingsBox.put('temperature', value);

  String get lastModelId =>
      _settingsBox.get('last_model_id', defaultValue: '') as String;

  set lastModelId(String value) => _settingsBox.put('last_model_id', value);

  bool get localApiServerEnabled =>
      _settingsBox.get('local_api_server_enabled', defaultValue: false) as bool;

  set localApiServerEnabled(bool value) =>
      _settingsBox.put('local_api_server_enabled', value);

  int get localApiServerPort =>
      (_settingsBox.get('local_api_server_port', defaultValue: 4891) as num)
          .toInt();

  set localApiServerPort(int value) =>
      _settingsBox.put('local_api_server_port', value);

  bool get localApiAllInterfaces =>
      _settingsBox.get('local_api_all_interfaces', defaultValue: false) as bool;

  set localApiAllInterfaces(bool value) =>
      _settingsBox.put('local_api_all_interfaces', value);

  // ── Hardware Settings ──────────────────────────────────────

  int get gpuLayers =>
      (_settingsBox.get('gpu_layers', defaultValue: 0) as num).toInt();

  set gpuLayers(int value) => _settingsBox.put('gpu_layers', value);

  String get backendType =>
      _settingsBox.get('backend_type', defaultValue: 'cpu') as String;

  set backendType(String value) => _settingsBox.put('backend_type', value);
}
