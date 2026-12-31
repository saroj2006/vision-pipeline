import { BadRequestException, Controller, Get, HttpCode, NotFoundException, Param, Post, UploadedFile, UseInterceptors } from '@nestjs/common';
import { FileInterceptor } from '@nestjs/platform-express';
import { DetectionsService } from './detections.service.js';

@Controller('detections')
export class DetectionsController {
  constructor(private readonly service: DetectionsService) {}

  @Post()
  @HttpCode(202)
  @UseInterceptors(FileInterceptor('image', { limits: { fileSize: 500_000 } }))
  submit(@UploadedFile() file?: Express.Multer.File) {
    if (!file?.mimetype.startsWith('image/')) throw new BadRequestException('Send an image in the "image" field');
    return this.service.submit(file.buffer);
  }

  @Get(':id')
  find(@Param('id') id: string) {
    const job = this.service.find(id);
    if (!job) throw new NotFoundException();
    return job;
  }
}
