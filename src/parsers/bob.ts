import * as fs from 'fs';
import * as path from 'path';
import { logger } from '../logger.js';
import type {
  ConversationMessage,
  SessionContext,
  SessionNotes,
  ToolUsageSummary,
  UnifiedSession,
} from '../types/index.js';
import type { BobSession } from '../types/schemas.js';
import { BobSessionSchema } from '../types/schemas.js';
import { extractTextFromBlocks } from '../utils/content.js';
import { findFiles, listSubdirectories } from '../utils/fs-helpers.js';
import { generateHandoffMarkdown } from '../utils/markdown.js';
import { cleanSummary, homeDir } from '../utils/parser-helpers.js';
import { classifyToolName } from '../types/tool-names.js';
import type { VerbosityConfig } from '../config/index.js';
import { getPreset } from '../config/index.js';
import { fileSummary, mcpSummary, shellSummary, SummaryCollector, truncate } from '../utils/tool-summarizer.js';

const bobHome = process.env.BOB_CLI_HOME || homeDir();
const BOB_BASE_DIR = path.join(bobHome, '.bob', 'tmp');

/** Automated retry message marker — Bob injects these internally */
const AUTO_MESSAGE_MARKER = 'This is an automated message, do not respond, just act on it';

/** Strip `<thinking>...</thinking>` blocks from assistant content */
function stripThinkingBlocks(text: string): string {
  return text.replace(/<thinking>[\s\S]*?<\/thinking>/g, '').trim();
}

/**
 * Find all Bob session files: ~/.bob/tmp/<hash>/chats/session-*.json
 */
async function findSessionFiles(): Promise<string[]> {
  const results: string[] = [];

  if (fs.existsSync(BOB_BASE_DIR)) {
    for (const projectDir of listSubdirectories(BOB_BASE_DIR)) {
      if (path.basename(projectDir) === 'bin') continue;
      const chatsDir = path.join(projectDir, 'chats');
      results.push(
        ...findFiles(chatsDir, {
          match: (entry) => entry.name.startsWith('session-') && entry.name.endsWith('.json'),
          recursive: false,
        }),
      );
    }
  }

  return results;
}

/**
 * Parse a single Bob session file
 */
function parseSessionFile(filePath: string): BobSession | null {
  try {
    const content = fs.readFileSync(filePath, 'utf8');
    const result = BobSessionSchema.safeParse(JSON.parse(content));
    if (result.success) return result.data;
    logger.debug('bob: session validation failed', filePath, result.error.message);
    return null;
  } catch (err) {
    logger.debug('bob: failed to parse session file', filePath, err);
    return null;
  }
}

/**
 * Extract text content from Bob message (handles both string and array formats)
 */
function extractBobContent(content: string | Array<{ text?: string; type?: string }>): string {
  return extractTextFromBlocks(content as string | Array<{ type: string; text?: string }>);
}

/**
 * Check if a message is an automated retry message
 */
function isAutoMessage(content: string | Array<{ text?: string; type?: string }>): boolean {
  const text = typeof content === 'string' ? content : extractBobContent(content);
  return text.includes(AUTO_MESSAGE_MARKER);
}

/**
 * Extract CWD from tool call arguments — scan for absolute paths and find the
 * longest common directory prefix.
 */
function extractCwdFromToolCalls(session: BobSession): string {
  const paths: string[] = [];

  for (const msg of session.messages) {
    if (msg.type !== 'bob-shell' || !msg.toolCalls) continue;
    for (const tc of msg.toolCalls) {
      const args = tc.args;
      if (!args) continue;

      // Extract paths from file_path, dir_path, path keys
      for (const key of ['file_path', 'dir_path', 'path']) {
        const val = args[key];
        if (typeof val === 'string' && val.startsWith('/')) {
          paths.push(path.dirname(val));
        }
      }

      // Extract paths from execute_command commands
      if (tc.name === 'execute_command') {
        const cmd = (args.command as string) || '';
        const absMatch = cmd.match(/(?:^|\s)(\/[\w/.+-]+)/);
        if (absMatch) paths.push(path.dirname(absMatch[1]));
      }
    }
  }

  if (paths.length === 0) return '';

  // Compute longest common directory prefix
  const segments = paths.map((p) => p.split('/'));
  const common: string[] = [];
  for (let i = 0; i < segments[0].length; i++) {
    const seg = segments[0][i];
    if (segments.every((s) => s[i] === seg)) {
      common.push(seg);
    } else {
      break;
    }
  }

  return common.join('/') || '';
}

/**
 * Extract first real user message (skipping automated messages)
 */
function extractFirstUserMessage(session: BobSession): string {
  for (const msg of session.messages) {
    if (msg.type === 'user' && msg.content && !isAutoMessage(msg.content)) {
      return extractBobContent(msg.content);
    }
  }
  return '';
}

/**
 * Extract tool usage summaries and files modified using shared SummaryCollector
 */
function extractToolData(sessionData: BobSession, config?: VerbosityConfig): { summaries: ToolUsageSummary[]; filesModified: string[] } {
  const collector = new SummaryCollector(config);

  for (const msg of sessionData.messages) {
    if (msg.type !== 'bob-shell' || !msg.toolCalls) continue;
    for (const tc of msg.toolCalls) {
      const { name, args, result, status } = tc;
      const category = classifyToolName(name);
      if (!category) continue;

      const fp = (args?.file_path as string) || (args?.path as string) || (args?.dir_path as string) || '';
      const resultStr = result?.[0]?.functionResponse?.response?.output;
      const isError = status ? !['ok', 'success', 'completed'].includes(status.toLowerCase()) : false;

      switch (category) {
        case 'write': {
          collector.add(name, fileSummary('write', fp), {
            data: { category: 'write', filePath: fp },
            filePath: fp,
            isWrite: true,
            isError,
          });
          break;
        }
        case 'read':
          collector.add(name, fileSummary('read', fp), {
            data: { category: 'read', filePath: fp },
            filePath: fp,
            isError,
          });
          break;
        case 'shell': {
          const cmd = (args?.command as string) || (args?.cmd as string) || '';
          const output = resultStr ? String(resultStr) : '';
          collector.add(name, shellSummary(cmd, output || undefined), {
            data: { category: 'shell', command: cmd, ...(output ? { stdoutTail: output.slice(-500) } : {}) },
            isError,
          });
          break;
        }
        case 'edit': {
          collector.add(name, fileSummary('edit', fp), {
            data: { category: 'edit', filePath: fp },
            filePath: fp,
            isWrite: true,
            isError,
          });
          break;
        }
        case 'grep': {
          const pattern = (args?.pattern as string) || (args?.query as string) || '';
          collector.add(name, `grep "${truncate(pattern, 40)}"`, {
            data: { category: 'grep', pattern, ...(fp ? { targetPath: fp } : {}) },
            isError,
          });
          break;
        }
        case 'glob': {
          const pattern = (args?.pattern as string) || fp;
          collector.add(name, `glob ${truncate(pattern, 50)}`, {
            data: { category: 'glob', pattern },
            isError,
          });
          break;
        }
        case 'search':
          collector.add(name, `search "${truncate((args?.query as string) || '', 50)}"`, {
            data: { category: 'search', query: (args?.query as string) || '' },
            isError,
          });
          break;
        case 'fetch':
          collector.add(name, `fetch ${truncate((args?.url as string) || '', 60)}`, {
            data: {
              category: 'fetch',
              url: (args?.url as string) || '',
              ...(resultStr ? { resultPreview: String(resultStr).slice(0, 100) } : {}),
            },
            isError,
          });
          break;
        case 'task': {
          const desc = (args?.description as string) || (args?.prompt as string) || '';
          const agentType = (args?.subagent_type as string) || undefined;
          collector.add(name, `task "${truncate(desc, 60)}"${agentType ? ` (${agentType})` : ''}`, {
            data: { category: 'task', description: desc, ...(agentType ? { agentType } : {}) },
            isError,
          });
          break;
        }
        case 'ask': {
          const question = truncate((args?.question as string) || (args?.prompt as string) || '', 80);
          collector.add(name, `ask: "${question}"`, {
            data: { category: 'ask', question },
            isError,
          });
          break;
        }
        default: {
          const argsStr = args ? JSON.stringify(args).slice(0, 100) : '';
          collector.add(name, mcpSummary(name, argsStr, resultStr), {
            data: {
              category: 'mcp',
              toolName: name,
              ...(argsStr ? { params: argsStr } : {}),
              ...(resultStr ? { result: String(resultStr).slice(0, 100) } : {}),
            },
            isError,
          });
        }
      }
    }
  }

  return { summaries: collector.getSummaries(), filesModified: collector.getFilesModified() };
}

/**
 * Extract session notes from thoughts, model info, and token usage
 */
function extractSessionNotes(sessionData: BobSession): SessionNotes {
  const notes: SessionNotes = {};
  const reasoning: string[] = [];

  for (const msg of sessionData.messages) {
    if (msg.type !== 'bob-shell') continue;

    if (msg.model && !notes.model) notes.model = msg.model;

    if (msg.tokens) {
      if (!notes.tokenUsage) notes.tokenUsage = { input: 0, output: 0 };
      notes.tokenUsage.input += msg.tokens.input || 0;
      notes.tokenUsage.output += msg.tokens.output || 0;

      if (msg.tokens.cached) {
        if (!notes.cacheTokens) notes.cacheTokens = { creation: 0, read: 0 };
        notes.cacheTokens.read += msg.tokens.cached;
      }
      if (msg.tokens.thoughts) {
        notes.thinkingTokens = (notes.thinkingTokens || 0) + msg.tokens.thoughts;
      }
    }

    // Extract thinking highlights — last entry in thoughts[] has the final text
    if (msg.thoughts && msg.thoughts.length > 0 && reasoning.length < 5) {
      const lastThought = msg.thoughts[msg.thoughts.length - 1];
      const text = lastThought.description || lastThought.subject || '';
      if (text.length > 10) reasoning.push(truncate(text, 200));
    }
  }

  if (reasoning.length > 0) notes.reasoning = reasoning;
  return notes;
}

/**
 * Parse all Bob sessions
 */
export async function parseBobSessions(): Promise<UnifiedSession[]> {
  const files = await findSessionFiles();
  const sessions: UnifiedSession[] = [];

  for (const filePath of files) {
    try {
      const session = parseSessionFile(filePath);
      if (!session || !session.sessionId) continue;

      const cwd = extractCwdFromToolCalls(session);
      const firstUserMessage = extractFirstUserMessage(session);
      const summary = cleanSummary(firstUserMessage);

      const fileStats = fs.statSync(filePath);
      const content = fs.readFileSync(filePath, 'utf8');
      const lines = content.split('\n').length;

      sessions.push({
        id: session.sessionId,
        source: 'bob',
        cwd,
        repo: '',
        lines,
        bytes: fileStats.size,
        createdAt: new Date(session.startTime),
        updatedAt: new Date(session.lastUpdated),
        originalPath: filePath,
        summary: summary || undefined,
      });
    } catch (err) {
      logger.debug('bob: skipping unparseable session', filePath, err);
    }
  }

  return sessions
    .filter((s) => s.summary && s.summary.length > 0)
    .sort((a, b) => b.updatedAt.getTime() - a.updatedAt.getTime());
}

/**
 * Extract context from a Bob session for cross-tool continuation
 */
export async function extractBobContext(session: UnifiedSession, config?: VerbosityConfig): Promise<SessionContext> {
  const resolvedConfig = config ?? getPreset('standard');
  const sessionData = parseSessionFile(session.originalPath);
  const recentMessages: ConversationMessage[] = [];
  let filesModified: string[] = [];
  const pendingTasks: string[] = [];
  let toolSummaries: ToolUsageSummary[] = [];
  let sessionNotes: SessionNotes | undefined;

  if (sessionData) {
    const toolData = extractToolData(sessionData, resolvedConfig);
    toolSummaries = toolData.summaries;
    filesModified = toolData.filesModified;
    sessionNotes = extractSessionNotes(sessionData);

    for (const msg of sessionData.messages.slice(-resolvedConfig.recentMessages * 2)) {
      // Skip automated retry messages
      if (isAutoMessage(msg.content)) continue;

      // Extract pending tasks from thoughts
      if (msg.type === 'bob-shell' && msg.thoughts && pendingTasks.length < 5) {
        for (const thought of msg.thoughts) {
          if (pendingTasks.length >= 5) break;
          const subject = thought.subject?.toLowerCase() || '';
          const description = thought.description?.toLowerCase() || '';
          if (
            subject.includes('todo') ||
            subject.includes('next') ||
            subject.includes('remaining') ||
            subject.includes('need to') ||
            description.includes('need to') ||
            description.includes('next step')
          ) {
            const taskText = thought.subject || thought.description || '';
            if (taskText && taskText.length > 0) pendingTasks.push(taskText);
          }
        }
      }

      if (msg.type === 'user') {
        recentMessages.push({
          role: 'user',
          content: extractBobContent(msg.content),
          timestamp: new Date(msg.timestamp),
        });
      } else if (msg.type === 'bob-shell') {
        const textContent = stripThinkingBlocks(extractBobContent(msg.content));
        if (textContent) {
          recentMessages.push({
            role: 'assistant',
            content: textContent,
            timestamp: new Date(msg.timestamp),
          });
        }
      }
    }
  }

  const trimmed = recentMessages.slice(-resolvedConfig.recentMessages);

  const markdown = generateHandoffMarkdown(
    session,
    trimmed,
    filesModified,
    pendingTasks,
    toolSummaries,
    sessionNotes,
    resolvedConfig,
  );

  return {
    session: sessionNotes?.model ? { ...session, model: sessionNotes.model } : session,
    recentMessages: trimmed,
    filesModified,
    pendingTasks,
    toolSummaries,
    sessionNotes,
    markdown,
  };
}
