import { Injectable, OnModuleDestroy, OnModuleInit } from '@nestjs/common';
import { randomUUID } from 'node:crypto';
import { Consumer, Kafka, Producer } from 'kafkajs';

export interface Job {
  id: string;
  status: 'pending' | 'done' | 'failed';
  detections?: { label: string; confidence: number; box: number[] }[];
  error?: string;
}

const MAX_JOBS = 1000;

@Injectable()
export class DetectionsService implements OnModuleInit, OnModuleDestroy {
  private readonly jobs = new Map<string, Job>();
  private readonly producer: Producer;
  private readonly consumer: Consumer;
  private readonly kafka = new Kafka({ clientId: 'gateway', brokers: [process.env.KAFKA_BROKER ?? 'localhost:9092'] });

  constructor() {
    this.producer = this.kafka.producer();
    this.consumer = this.kafka.consumer({ groupId: 'gateway-results' });
  }

  async onModuleInit() {
    const admin = this.kafka.admin();
    await admin.connect();
    await admin.createTopics({
      waitForLeaders: true,
      topics: [{ topic: 'images', numPartitions: 3 }, { topic: 'detections', numPartitions: 1 }],
    });
    await admin.disconnect();
    await this.producer.connect();
    await this.consumer.connect();
    await this.consumer.subscribe({ topic: 'detections' });
    await this.consumer.run({
      eachMessage: async ({ message }) => {
        if (message.value) this.complete(JSON.parse(message.value.toString()) as Job);
      },
    });
  }

  async onModuleDestroy() {
    await Promise.all([this.producer.disconnect(), this.consumer.disconnect()]);
  }

  async submit(image: Buffer): Promise<Job> {
    const job: Job = { id: randomUUID(), status: 'pending' };
    this.jobs.set(job.id, job);
    if (this.jobs.size > MAX_JOBS) this.jobs.delete(this.jobs.keys().next().value!);
    try {
      await this.producer.send({
        topic: 'images',
        messages: [{ key: job.id, value: JSON.stringify({ id: job.id, image: image.toString('base64') }) }],
      });
    } catch (e) {
      this.jobs.delete(job.id);
      throw e;
    }
    return job;
  }

  complete(result: Job) {
    if (this.jobs.has(result.id)) this.jobs.set(result.id, result);
  }

  find(id: string) {
    return this.jobs.get(id);
  }
}
