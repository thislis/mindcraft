import OpenAIApi from 'openai';
import { strictFormat } from '../utils/text.js';

function cloneMessage(message) {
    return {
        ...message,
        content: Array.isArray(message.content)
            ? message.content.map(part => ({ ...part }))
            : message.content
    };
}

function formatMessages(messages) {
    if (messages.some(message => Array.isArray(message.content))) {
        return messages.map(message => ({
            ...message,
            content: typeof message.content === 'string'
                ? message.content.trim()
                : message.content
        }));
    }
    return strictFormat(messages);
}

function normalizeBaseUrl(url) {
    const parsed = new URL(url);
    if (parsed.pathname === '/' || parsed.pathname === '') {
        parsed.pathname = '/v1';
    }
    return parsed.toString().replace(/\/$/, '');
}

export class LMStudio {
    static prefix = 'lmstudio';

    constructor(model_name, url, params) {
        this.model_name = model_name;
        const { apiKey, ...requestParams } = params || {};
        this.params = requestParams;
        this.url = normalizeBaseUrl(url || 'http://127.0.0.1:1234/v1');

        this.openai = new OpenAIApi({
            apiKey: apiKey || process.env.LMSTUDIO_API_KEY || 'lm-studio',
            baseURL: this.url
        });
    }

    async sendRequest(turns, systemMessage, stop_seq = '***') {
        let messages = [{ role: 'system', content: systemMessage }]
            .concat(turns.map(cloneMessage));
        messages = formatMessages(messages);

        const pack = {
            model: this.model_name || 'local-model',
            messages,
            stop: stop_seq,
            ...(this.params || {})
        };

        let res = null;
        try {
            console.log('Awaiting LM Studio local response from model', pack.model);
            const completion = await this.openai.chat.completions.create(pack);
            if (completion.choices[0].finish_reason === 'length')
                throw new Error('Context length exceeded');
            console.log('Received.');
            res = completion.choices[0].message.content;
        } catch (err) {
            const message = err?.message || '';
            if ((message === 'Context length exceeded' || message.toLowerCase().includes('context length')) && turns.length > 1) {
                console.log('Context length exceeded, trying again with shorter context.');
                return await this.sendRequest(turns.slice(1), systemMessage, stop_seq);
            } else if (message.includes('image_url') || message.includes('image')) {
                console.log(err);
                res = 'Vision is only supported by certain models.';
            } else {
                console.log(err);
                res = 'My brain disconnected, try again.';
            }
        }
        return res;
    }

    async sendVisionRequest(messages, systemMessage, imageBuffer) {
        const imageMessages = messages.map(cloneMessage);
        imageMessages.push({
            role: 'user',
            content: [
                { type: 'text', text: systemMessage },
                {
                    type: 'image_url',
                    image_url: {
                        url: `data:image/jpeg;base64,${imageBuffer.toString('base64')}`
                    }
                }
            ]
        });

        return this.sendRequest(imageMessages, systemMessage);
    }

    async embed(_) {
        throw new Error('Embeddings are not supported by the LM Studio provider. Set profile.embedding to a supported embedding provider to avoid word-overlap fallback.');
    }
}
