import 'reflect-metadata';
import { Module } from '@nestjs/common';
import { NestFactory } from '@nestjs/core';
import { DetectionsController } from './detections.controller.js';
import { DetectionsService } from './detections.service.js';

@Module({ controllers: [DetectionsController], providers: [DetectionsService] })
class AppModule {}

async function bootstrap() {
  const app = await NestFactory.create(AppModule);
  app.enableShutdownHooks();
  await app.listen(process.env.PORT ?? 3000);
}
void bootstrap();
